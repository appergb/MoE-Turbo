"""Generate locally from one conversation. Run with .venv\\Scripts\\python.exe."""

import argparse
import codecs
import hashlib
import json
import random
import sys
import tempfile
import time
from pathlib import Path

import psutil

from qwen_local.chat import TextTokenizer, chat_ids
from qwen_local.lowbit_engine import GGUF_BACKENDS
from qwen_local.resume import Snapshot, awake
from setup_tools.fetch import REV, ROOT


def needle(tok, length, seed, effort="high"):
    """Reproducible three-key retrieval, with no answer in the final query."""
    rng = random.Random(seed)
    labels = ["ORCHID", "COBALT", "JUNIPER"]
    targets = [str(x) for x in rng.sample(range(100000, 1000000), 3)]
    prefix = (
        "Read this engineering log. Remember the six-digit deployment codes for ORCHID, COBALT and JUNIPER.\n"
    )
    query = "\nReport the deployment codes for ORCHID, COBALT and JUNIPER in this order. Output only the three six-digit codes separated by spaces."
    marker = "XXXX"
    prompt = chat_ids(tok, [{"role": "user", "content": prefix + marker + query}], effort)
    anchor = tok.model.encode_ordinary(marker)
    idx = next(i for i in range(len(prompt)) if prompt[i : i + len(anchor)] == anchor)
    start, end = prompt[:idx], prompt[idx + len(anchor) :]
    size = length - len(start) - len(end)
    if size < 500:
        raise ValueError("retrieval test needs at least 600 tokens")
    components = "parser indexer worker cache relay queue client server logger router engine compiler".split()
    actions = "build lint test publish migrate merge deploy import export compile resolve verify".split()
    states = "ready completed pending retried skipped archived recorded validated".split()

    def record(i):
        return (
            f"job {i:06d} {rng.choice(components)} {rng.choice(actions)} {rng.choice(states)} "
            f"duration {rng.randrange(1000)}ms, region {rng.choice('ABCDEFGH')}.\n"
        )

    text = "".join(record(i) for i in range(size // 16 + 10))
    body = tok.model.encode_ordinary(text)[:size]
    if len(body) < size:
        raise RuntimeError("short test corpus")
    offsets = []
    for label, value, depth in zip(labels, targets, (0.05, 0.5, 0.95)):
        content = tok.model.encode_ordinary(
            f"\nIMPORTANT: The deployment code for project {label} is {value}.\n"
        )
        j = int(size * depth)
        offsets.append(len(start) + j)
        body[j : j + len(content)] = content
    return start + body + end, {"keys": labels, "offsets": offsets, "expected": targets}


def sample(scores, effort, generated, greedy):
    import torch

    if greedy:
        return scores.argmax().item()
    thinking = effort != "off"
    if not thinking and generated:
        scores[list(set(generated))] -= 1.5
    values, ids = torch.topk(scores, 20)
    probs = (values / (1.0 if thinking else 0.7)).softmax(-1)
    mask = probs.cumsum(-1) - probs >= (0.95 if thinking else 0.8)
    probs.masked_fill_(mask, 0)
    return ids[torch.multinomial(probs, 1)].item()


def generate(engine, tok, ids, limit, effort, greedy, output, mtp=False):
    import torch

    from reference_backend.engine import log

    process = psutil.Process()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    engine.capture = bool(mtp)
    logits = engine.prefill(ids, limit)
    torch.cuda.synchronize()
    prefill = time.perf_counter() - begin
    generated = []
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    latencies = []
    before = engine.experts.stats.copy()
    first = previous = None
    proposal = None
    reason = "length"

    def choose(scores):
        return sample(scores, effort, generated, greedy)

    for i in range(limit):
        if i == 0:
            token = choose(logits[-1])
        elif mtp:
            if proposal is None:
                from reference_backend.mtp import Proposal

                proposal = Proposal(engine, ids, mtp)
            token = proposal.next(generated[-1], limit - i, choose)
        else:
            token = choose(engine.step([generated[-1]])[-1])
        now = time.perf_counter()
        if first is None:
            first = now
            log(f"first token after {first - begin:.3f}s, {len(ids)} prompt tokens")
        else:
            latencies.append(now - previous)
        previous = now
        if token in (248044, 248046):
            reason = "eos"
            break
        generated.append(token)
        output(decoder.decode(tok.model.decode_single_token_bytes(token)))
    output(decoder.decode(b"", final=True))
    stats = engine.experts.stats - before
    # EOS is control data. Exclude its iteration from the visible-token rate.
    times = latencies[: max(0, len(generated) - 1)]
    text = tok.model.decode(generated)
    result = {
        "revision": REV,
        "engine": engine.backend,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "prompt_tokens": len(ids),
        "prefill_seconds": prefill,
        "prefill_tps": len(ids) / prefill,
        "ttft_seconds": first - begin,
        "generated_tokens": len(generated),
        "finish": reason,
        "decode_steps": len(times),
        "decode_seconds": sum(times),
        "decode_tps": len(times) / sum(times) if times else None,
        "seconds_per_step": times,
        "decode_experts_including_eos": dict(stats),
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "peak_rss_mib": process.memory_info().peak_wset / 2**20,
        "effort": effort,
        "greedy": greedy,
        "text": text,
        "ids": generated,
    }
    if proposal is not None:
        result["mtp_depth"] = mtp
        result["mtp_rounds"] = proposal.rounds
        result["mtp_attempts"] = proposal.attempts
        result["mtp_accepted"] = proposal.accepted
    return result


def main():
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--file", type=Path)
    source.add_argument("--messages", type=Path, help="JSON list, or object with messages and optional tools")
    source.add_argument("--needle", type=int, help="exact number of input tokens")
    p.add_argument("--image", type=Path)
    p.add_argument("--video", type=Path)
    p.add_argument("--max-new", type=int, help="combined thinking and answer budget (text default 16384)")
    p.add_argument("--cache-gib", type=float, help="BF16 expert cache, default 12 GiB")
    p.add_argument("--chunk", type=int, help="BF16 prefill chunk, default 4096")
    p.add_argument("--effort", default="xhigh", choices=["off", "low", "high", "xhigh"])
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--reference", action="store_true")
    p.add_argument(
        "--mtp",
        type=int,
        nargs="?",
        const=1,
        choices=range(5),
        help="number of native MTP candidates per target verification",
    )
    p.add_argument(
        "--backend",
        choices=["auto", "stream", "packed", *GGUF_BACKENDS, "ternary"],
        default="auto",
        help="auto uses Q4_K_M for text and BF16 for visual or reference requests",
    )
    p.add_argument("--draft", choices=["mtp", "df2", "none"], help="low-bit speculative decoder")
    p.add_argument("--threads", type=int, help="CPU expert workers for low-bit inference")
    p.add_argument("--ple", choices=["iq4_nl", "bf16", "q8"], help="n-gram table for PolyStrata")
    p.add_argument(
        "--fresh-profile", action="store_true", help="use the stock expert profile without updating it"
    )
    p.add_argument("--seed", type=int, default=83427)
    p.add_argument("--result", type=Path)
    p.add_argument("--trace", type=Path, help="record selected experts and CPU time on the packed backend")
    p.add_argument("--resume", action="store_true", help="checkpoint long text prefill at layers 20 and 36")
    args = p.parse_args()
    bf16 = (
        args.reference
        or args.trace
        or args.resume
        or args.image
        or args.video
        or args.mtp is not None
        or args.cache_gib is not None
        or args.chunk is not None
    )
    from local import STATE, ask, get

    if STATE.exists():
        service = get()
        if service and service.get("version") == "qwen4-local/1":
            if (
                not bf16
                and args.backend in ("auto", "q4")
                and (args.file or args.prompt)
                and not (args.result or args.threads or args.draft or args.ple or args.fresh_profile)
            ):
                ask(args)
                return
            if service.get("loaded") or service.get("state") == "loading":
                p.error("The local model is running. Use Qwen4.cmd stop before starting a separate engine.")
    if args.backend in ("auto", "q4") and not bf16:
        from qwen_local.lowbit_engine import available, setup_production, verify_package

        setup_production()
        verify_package()

        if not available("q4", args.draft or "df2"):
            p.error("Q4_K_M or its runtime is missing. See README.md for the installation checks.")
        args.backend = "q4"
        args.production = True
    native = args.backend in GGUF_BACKENDS or args.backend == "ternary"
    if args.max_new is None:
        args.max_new = 16384 if args.backend in GGUF_BACKENDS else 4096
    args.chunk = 4096 if args.chunk is None else args.chunk
    args.cache_gib = 12 if args.cache_gib is None else args.cache_gib
    if not (1 <= args.max_new <= 1048576 and 1 <= args.chunk <= 8192 and args.cache_gib >= 0):
        p.error("invalid generation budget, chunk size or cache size")
    if (args.needle is not None or args.messages) and (args.image or args.video):
        p.error("use --prompt or --file with visual input")
    if native:
        if bf16:
            p.error(
                "use --backend packed for visual input, --reference, --trace, --resume, --mtp, --chunk or --cache-gib"
            )
        if args.threads is not None and not 1 <= args.threads <= 32:
            p.error("--threads must be between 1 and 32")
        if args.backend == "ternary" and (args.ple or args.fresh_profile or args.draft == "df2"):
            p.error("TernaryNet uses its own Q8 table and supports --draft mtp or none")
        from qwen_local.lowbit_engine import launch

        with awake():
            launch(args, TextTokenizer(), chat_ids, needle)
        return
    if args.threads is not None or args.draft or args.ple or args.fresh_profile:
        p.error("native options require an installed low-bit backend")
    import torch

    from reference_backend.engine import Engine, log, tokenizer

    torch.manual_seed(args.seed)
    load_time = time.perf_counter()
    tok = tokenizer()
    probe = None
    tools = None
    with awake(), tempfile.TemporaryDirectory(prefix="qwen-kv-", dir=ROOT.parent) as tmp:
        engine = Engine(tmp, args.cache_gib, args.reference, args.chunk, args.backend)
        try:
            if args.trace:
                if engine.backend != "packed_bf16":
                    p.error("--trace requires the packed backend")
                engine.experts.trace = []
            if args.needle is not None:
                ids, probe = needle(tok, args.needle, args.seed, args.effort)
            else:
                if args.messages:
                    request = json.loads(args.messages.read_text(encoding="utf-8-sig"))
                    if isinstance(request, list):
                        messages = request
                    else:
                        messages, tools = request["messages"], request.get("tools")
                else:
                    content = args.prompt if args.file is None else args.file.read_text(encoding="utf-8-sig")
                    messages = [{"role": "user", "content": content}]
                if args.image or args.video:
                    from reference_backend.vision import prepare

                    ids = prepare(engine, tok, messages, args.effort, args.image, args.video)
                else:
                    ids = chat_ids(tok, messages, args.effort, tools)
            snap = None
            if args.resume:
                if args.reference or args.image or args.video or len(ids) <= 32768 or len(ids) % 4:
                    p.error("--resume requires long text input over 32768 tokens aligned to a 4-token block")
                snap = Snapshot(ids, args.max_new, args.chunk)
                engine.snapshot = snap
                engine.folder = snap.folder
            log(f"input ready: {len(ids)} tokens, seed {args.seed}")
            setup = time.perf_counter() - load_time
            use_mtp = 3 if args.mtp is None else args.mtp
            if (
                engine.backend != "packed_bf16"
                or len(ids) + args.max_new > 32768
                or len(engine.experts.records) <= 40
            ):
                use_mtp = 0
            if args.mtp and use_mtp == 0:
                log("MTP needs the packed backend and GPU-resident KV. Using the full target alone.")

            def emit(text):
                print(text, end="", flush=True)

            with torch.inference_mode():
                result = generate(engine, tok, ids, args.max_new, args.effort, args.greedy, emit, use_mtp)
            print()
            result["setup_seconds"] = setup
            result["seed"] = args.seed
            result["prompt_ids_sha256"] = hashlib.sha256(
                torch.tensor(ids, dtype=torch.int32).numpy()
            ).hexdigest()
            if probe:
                answer = (
                    result["text"].split("</think>")[-1]
                    if args.effort == "off" or "</think>" in result["text"]
                    else ""
                )
                probe["found"] = [key in answer for key in probe["expected"]]
                probe["exact"] = answer.strip() == " ".join(probe["expected"])
                result["retrieval"] = probe
            if args.result:
                args.result.parent.mkdir(parents=True, exist_ok=True)
                args.result.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
            if args.trace:
                args.trace.parent.mkdir(parents=True, exist_ok=True)
                args.trace.write_text(json.dumps(engine.experts.trace))
            log(json.dumps({k: v for k, v in result.items() if k not in ("ids", "text", "seconds_per_step")}))
            engine.snapshot = None
        finally:
            engine.close()
        if snap:
            snap.done()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
