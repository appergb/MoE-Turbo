"""Read-only inference monitor telemetry history and self-contained dashboard UI."""

from collections import deque
import json
import threading
import time

THRESHOLDS = {
    "gpu_util": {"warn": 85.0, "crit": 95.0, "unit": "%"},
    "cpu_util": {"warn": 80.0, "crit": 95.0, "unit": "%"},
    "vram_pct": {"warn": 96.0, "crit": 98.5, "unit": "%"},
    "ram_pct": {"warn": 85.0, "crit": 95.0, "unit": "%"},
    "gpu_temp": {"warn": 78.0, "crit": 85.0, "unit": "°C"},
    "nvme_pct": {"warn": 85.0, "crit": 95.0, "unit": "%"},
}


def _num(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _compute_expert_metrics(native: dict) -> dict:
    expert_hits = native.get("expert_cache_hits")
    expert_misses = native.get("expert_cache_misses")
    expert_total = None
    expert_hit_rate = None
    expert_rate_source = None
    if _num(expert_hits) is not None and _num(expert_misses) is not None:
        expert_total = expert_hits + expert_misses
        if expert_total > 0:
            expert_hit_rate = expert_hits / expert_total
            expert_rate_source = "native_cache_counters"
    elif _num(native.get("gpu_experts")) is not None and _num(native.get("cpu_experts")) is not None:
        expert_total = native["gpu_experts"] + native["cpu_experts"]
        if expert_total > 0:
            expert_hit_rate = native["gpu_experts"] / expert_total
            expert_rate_source = "gpu_residency_proxy"
    return dict(
        cache_hit_rate=expert_hit_rate,
        cache_hits=expert_hits,
        cache_misses=expert_misses,
        cache_total=expert_total,
        cache_rate_source=expert_rate_source,
        gpu_experts=native.get("gpu_experts"),
        cpu_experts=native.get("cpu_experts"),
        tmac_cpu_experts=native.get("tmac_cpu_experts"),
        htod_bytes=native.get("htod_bytes"),
        htod_count=native.get("htod_count"),
        cpu_ms=native.get("cpu_ms"),
        route_wait_ms=native.get("route_wait_ms"),
        stage_wait_ms=native.get("stage_wait_ms"),
        draft_offered=native.get("drafts_offered"),
        draft_accepted=native.get("drafts_accepted"),
    )


def _compute_live_tps(native: dict):
    if _num(native.get("tokens")) is not None and _num(native.get("dur_ms")) and native["dur_ms"] > 0:
        return round(native["tokens"] * 1000.0 / native["dur_ms"], 2)
    if _num(native.get("generated")) is not None and _num(native.get("decode_ms")) and native["decode_ms"] > 0:
        return round(max(0, native["generated"] - 1) * 1000.0 / native["decode_ms"], 2)
    return 0.0


def _extract_totals(status: dict, inference: dict) -> tuple[int, int, int]:
    counters = status.get("counters") or {}
    active = inference.get("active") or []
    active_gen = sum(
        max(0, int(j.get("generated") or 0))
        for j in active
        if isinstance(j, dict) and not j.get("accounted")
    )
    active_pre = sum(
        max(
            0,
            int(
                j.get("prefill_computed")
                if j.get("prefill_computed") is not None
                else max(0, int(j.get("prefilled") or 0) - int(j.get("prefill_reused") or 0))
            ),
        )
        for j in active
        if isinstance(j, dict) and not j.get("accounted")
    )
    total_gen = (
        max(0, int(counters.get("generated_tokens") or 0))
        + max(0, int(inference.get("aborted_generated") or 0))
        + active_gen
    )
    total_pre = (
        max(0, int(counters.get("read_tokens") or 0))
        + max(0, int(inference.get("aborted_prefilled") or 0))
        + active_pre
    )
    total_cached = max(0, int(counters.get("cached_tokens") or 0))
    return total_gen, total_pre, total_cached


class MonitorHistory:
    """Thread-safe rolling time-series store for hardware utilization and token throughput."""

    def __init__(self, maxlen: int = 900):
        self.maxlen = max(60, int(maxlen))
        self.lock = threading.Lock()
        self.samples: deque[dict] = deque(maxlen=self.maxlen)
        self._prev_mono: float | None = None
        self._prev_gen: int | None = None
        self._prev_pre: int | None = None
        self._high_gen: int = 0
        self._high_pre: int = 0
        self._high_cached: int = 0
        self._active = 0.0
        self._baseline = 0

    def record(
        self,
        *,
        hardware: dict,
        status: dict,
        inference: dict,
        now_epoch: float | None = None,
        now_mono: float | None = None,
    ) -> dict:
        ts = time.time() if now_epoch is None else float(now_epoch)
        mono = time.monotonic() if now_mono is None else float(now_mono)
        raw_gen, raw_pre, raw_cached = _extract_totals(status, inference)

        gpu = hardware.get("gpu") if isinstance(hardware.get("gpu"), dict) else {}
        gpu_util = _num(gpu.get("utilization_percent"))
        vram_used = _num(gpu.get("memory_used_mib"))
        vram_total = _num(gpu.get("memory_total_mib"))
        vram_pct = _num(gpu.get("memory_percent"))
        if vram_pct is None and vram_used is not None and vram_total and vram_total > 0:
            vram_pct = round(100.0 * vram_used / vram_total, 1)
        gpu_temp = _num(gpu.get("temperature_c"))
        cpu_util = _num(hardware.get("cpu_percent"))
        ram_pct = _num(hardware.get("ram_percent"))

        with self.lock:
            total_gen = max(self._high_gen, raw_gen)
            total_pre = max(self._high_pre, raw_pre)
            total_cached = max(self._high_cached, raw_cached)
            self._high_gen = total_gen
            self._high_pre = total_pre
            self._high_cached = total_cached
            total_computed = total_gen + total_pre

            if self._prev_mono is None or mono <= self._prev_mono:
                dt = 0.0
                d_gen = 0
                d_pre = 0
                d_total = 0
            else:
                dt = mono - self._prev_mono
                d_gen = max(0, total_gen - (self._prev_gen or 0))
                d_pre = max(0, total_pre - (self._prev_pre or 0))
                d_total = d_gen + d_pre

            busy = inference.get("active_seconds")
            if busy is None:  # Older telemetry only reports token deltas.
                if self._prev_mono is None:
                    self._baseline = total_computed
                busy = self._active + (dt if d_total else 0.0)
            active_dt = max(0.0, busy - self._active) if dt else 0.0
            self._active = max(self._active, busy)
            tps = round(d_total / active_dt, 2) if active_dt else 0.0
            dtps = round(d_gen / active_dt, 2) if active_dt else 0.0
            self._prev_mono = mono
            self._prev_gen = total_gen
            self._prev_pre = total_pre

            point = dict(
                t=round(ts, 2),
                dt=round(dt, 6),
                active_dt=round(active_dt, 6),
                gpu=round(gpu_util, 1) if gpu_util is not None else None,
                cpu=round(cpu_util, 1) if cpu_util is not None else None,
                vram=round(vram_pct, 1) if vram_pct is not None else None,
                ram=round(ram_pct, 1) if ram_pct is not None else None,
                temp=round(gpu_temp, 1) if gpu_temp is not None else None,
                tps=tps,
                dtps=dtps,
                tok=d_total,
                gtok=d_gen,
                ptok=d_pre,
                c_tok=total_computed,
                c_gen=total_gen,
                c_pre=total_pre,
                act=int(inference.get("in_use", 0) or 0),
            )
            self.samples.append(point)
            return point

    def snapshot(self, *, uptime_seconds: float) -> tuple[list[dict], dict]:
        with self.lock:
            pts = list(self.samples)
            total_gen = self._high_gen
            total_pre = self._high_pre
            total_cached = self._high_cached
            active_seconds = self._active
            baseline = self._baseline

        total_computed = total_gen + total_pre
        latest_t = pts[-1]["t"] if pts else time.time()

        def window_rollup(span_s: int) -> dict:
            if not pts:
                return dict(
                    window_seconds=span_s,
                    actual_seconds=0.0,
                    active_seconds=0.0,
                    tokens=0,
                    generated=0,
                    prefill=0,
                    avg_tps=0.0,
                    avg_decode_tps=0.0,
                    peak_tps=0.0,
                    peak_decode_tps=0.0,
                )
            cutoff = latest_t - span_s
            sub = [p for p in pts if p["t"] > cutoff]
            if not sub:
                sub = [pts[-1]]
            elapsed = sum(p["dt"] for p in sub if p["dt"] > 0)
            if elapsed <= 0 and len(sub) >= 2:
                elapsed = max(0.0, sub[-1]["t"] - sub[0]["t"])
            toks = sum(p["tok"] for p in sub)
            gtoks = sum(p["gtok"] for p in sub)
            ptoks = sum(p["ptok"] for p in sub)
            peak_tps = max((p["tps"] for p in sub), default=0.0)
            peak_dtps = max((p["dtps"] for p in sub), default=0.0)
            busy = sum(p["active_dt"] for p in sub)
            avg_tps = round(toks / busy, 2) if busy > 0 else 0.0
            avg_dtps = round(gtoks / busy, 2) if busy > 0 else 0.0
            return dict(
                window_seconds=span_s,
                actual_seconds=round(elapsed, 1),
                active_seconds=round(busy, 6),
                tokens=toks,
                generated=gtoks,
                prefill=ptoks,
                avg_tps=avg_tps,
                avg_decode_tps=avg_dtps,
                peak_tps=round(peak_tps, 2),
                peak_decode_tps=round(peak_dtps, 2),
            )

        up = max(0.0, float(uptime_seconds))
        summary = dict(
            uptime_seconds=round(up, 1),
            session_total_tokens=total_computed,
            session_generated_tokens=total_gen,
            session_prefill_tokens=total_pre,
            session_cached_tokens=total_cached,
            session_active_seconds=round(active_seconds, 6),
            session_avg_tps=round((total_computed - baseline) / active_seconds, 2) if active_seconds else 0.0,
            current_total_tps=pts[-1]["tps"] if pts else 0.0,
            current_decode_tps=pts[-1]["dtps"] if pts else 0.0,
            windows={
                "60": window_rollup(60),
                "300": window_rollup(300),
                "900": window_rollup(900),
            },
        )
        return pts, summary


def build_dashboard_payload(
    *,
    model: str,
    status: dict,
    inference: dict,
    hardware: dict,
    history: MonitorHistory,
    uptime_seconds: float,
    poll_interval_ms: int,
    max_queue: int,
) -> dict:
    last = inference.get("last") or {}
    input_tokens = last.get("input")
    cached_tokens = last.get("cached")
    prefix_hit_rate = None
    if isinstance(input_tokens, int) and input_tokens > 0 and isinstance(cached_tokens, int):
        prefix_hit_rate = max(0.0, min(1.0, cached_tokens / input_tokens))
    native = status.get("native_last_decode") or {}
    experts = _compute_expert_metrics(native)
    ready = bool(status.get("loaded") and status.get("state") in ("ready", "generating"))
    live_tps = _compute_live_tps(native) if inference.get("processing", inference.get("in_use")) else 0.0

    with history.lock:
        empty = len(history.samples) == 0
    if empty:
        history.record(hardware=hardware, status=status, inference=inference)
    pts, throughput = history.snapshot(uptime_seconds=uptime_seconds)

    counters = status.get("counters") or {}
    draft_off = experts.get("draft_offered")
    draft_acc = experts.get("draft_accepted")
    draft_rate = None
    if _num(draft_off) and draft_off > 0 and _num(draft_acc) is not None:
        draft_rate = max(0.0, min(1.0, draft_acc / draft_off))

    return dict(
        timestamp=time.time(),
        model=model,
        availability=dict(
            ready=ready,
            state=status.get("state", "unknown"),
            uptime_seconds=round(max(0.0, uptime_seconds), 1),
            load_seconds=round(status["load_seconds"], 2) if _num(status.get("load_seconds")) is not None else None,
            warm_seconds=round(status["warm_seconds"], 2) if _num(status.get("warm_seconds")) is not None else None,
            generation=status.get("generation"),
            native_fault=status.get("native_fault", False),
            native_failure=status.get("native_failure"),
            native_stalled_s=status.get("native_stalled_s"),
        ),
        requests=dict(
            active=inference.get("in_use", 0),
            queued=inference.get("queued", 0),
            slots=inference.get("slots", 0),
            max_queue=max_queue,
            success=int(counters.get("success") or 0),
            canceled=int(counters.get("canceled") or 0),
            failed=int(counters.get("failed") or 0),
            peak_decode=status.get("native_peak_decode", 0),
        ),
        performance=dict(
            ttft_seconds=last.get("first_token_s"),
            first_text_seconds=last.get("first_text_s"),
            first_reasoning_seconds=last.get("first_reasoning_s"),
            first_tool_seconds=last.get("first_tool_s"),
            decode_tps=last.get("tps"),
            live_tps=live_tps,
            prefill_ms=last.get("prefill_ms"),
            prefix_hit_rate=prefix_hit_rate,
            cached_tokens=cached_tokens,
            last_input_tokens=input_tokens,
            last_output_tokens=last.get("output"),
            last_thinking_tokens=last.get("thinking"),
            last_finish=last.get("finish"),
            last_effort=last.get("effort"),
            last_seconds=last.get("seconds"),
            draft_accept_rate=draft_rate,
        ),
        experts=experts,
        hardware=hardware,
        runtime=dict(
            edition=status.get("edition"),
            quantization=status.get("quantization"),
            ple=status.get("ple"),
            kv_format=status.get("kv_format"),
            kv_backing=status.get("kv_backing"),
            kv_index=status.get("kv_index"),
            max_context=status.get("max_context"),
            threads=status.get("threads"),
            engine=status.get("engine"),
            engine_revision=status.get("engine_revision"),
            poll_interval_ms=poll_interval_ms,
        ),
        throughput=throughput,
        thresholds=THRESHOLDS,
        active_jobs=inference.get("active") or [],
        history=pts,
    )


def dashboard_html(data_path: str, poll_interval_ms: int) -> str:
    """Return a self-contained read-only telemetry monitor with stock-style line charts and zh/en i18n."""
    interval = max(100, int(poll_interval_ms))
    data_path_js = json.dumps(data_path)
    thresholds_js = json.dumps(THRESHOLDS)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen4 monitor</title>
<style>
:root {{
  color-scheme: dark;
  --bg: #000000;
  --surface: #050505;
  --border: #3a3a3a;
  --border-hi: #5a5a5a;
  --grid: #191919;
  --text: #eeeeee;
  --muted: #888888;
  --dim: #666666;
  --gpu: #38bdf8;
  --cpu: #c084fc;
  --vram: #94a3b8;
  --tps: #2ee66b;
  --dtps: #38bdf8;
  --warn: #f59e0b;
  --crit: #ff3b3b;
  font: 13px/1.45 ui-monospace, SFMono-Regular, Menlo, Consolas, "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", monospace;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-variant-numeric: tabular-nums;
  -webkit-font-smoothing: antialiased;
}}
main {{
  max-width: 1360px;
  margin: 0 auto;
  padding: 20px 22px 28px;
}}
.topbar {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 12px;
}}
.title-wrap {{
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}}
h1 {{
  font-size: 18px;
  font-weight: 600;
  margin: 0;
  letter-spacing: -0.01em;
}}
.state-tag {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: 1px solid var(--border);
  padding: 2px 8px;
  font-size: 11px;
  color: var(--muted);
  text-transform: uppercase;
}}
.state-tag .dot {{
  width: 7px;
  height: 7px;
  background: var(--dim);
  display: inline-block;
}}
.state-tag.ok {{ color: var(--tps); border-color: #1f5c34; }}
.state-tag.ok .dot {{ background: var(--tps); }}
.state-tag.busy {{ color: var(--gpu); border-color: #1e4f68; }}
.state-tag.busy .dot {{ background: var(--gpu); }}
.state-tag.warn {{ color: var(--warn); border-color: var(--warn); }}
.state-tag.warn .dot {{ background: var(--warn); }}
.state-tag.crit {{ color: var(--crit); border-color: var(--crit); }}
.state-tag.crit .dot {{ background: var(--crit); }}
.controls {{
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}}
.seg {{
  display: inline-flex;
  border: 1px solid var(--border);
}}
.seg button {{
  appearance: none;
  background: transparent;
  border: 0;
  border-right: 1px solid var(--border);
  color: var(--muted);
  font: inherit;
  font-size: 12px;
  padding: 3px 9px;
  cursor: pointer;
}}
.seg button:last-child {{ border-right: 0; }}
.seg button:hover {{ color: var(--text); background: #111; }}
.seg button.active {{ color: var(--bg); background: var(--text); font-weight: 600; }}

.alert-bar {{
  border: 1px solid var(--border);
  padding: 7px 12px;
  margin-bottom: 12px;
  font-size: 12px;
  color: var(--muted);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}}
.alert-bar.warn {{
  border-color: var(--warn);
  color: var(--warn);
  background: rgba(245, 158, 11, 0.08);
}}
.alert-bar.crit {{
  border-color: var(--crit);
  color: var(--crit);
  background: rgba(255, 59, 59, 0.10);
  font-weight: 600;
}}
.alert-rules {{
  color: var(--dim);
  font-weight: 400;
  font-size: 11px;
}}
.alert-bar.warn .alert-rules, .alert-bar.crit .alert-rules {{ color: inherit; opacity: 0.85; }}

.grid {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 12px;
}}
@media (max-width: 1120px) {{
  .grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
@media (max-width: 640px) {{
  .grid {{ grid-template-columns: 1fr; }}
  main {{ padding: 14px; }}
}}
section.card {{
  border: 1px solid var(--border);
  padding: 12px 13px;
  background: var(--bg);
  min-width: 0;
}}
section.card.card-warn {{ border-color: var(--warn); }}
section.card.card-crit {{ border-color: var(--crit); }}
h2 {{
  color: #aaa;
  font-size: 11px;
  font-weight: 500;
  margin: 0 0 10px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}}
dl {{
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  gap: 5px 10px;
  margin: 0;
}}
dt {{
  color: var(--muted);
  white-space: nowrap;
}}
dd {{
  margin: 0;
  text-align: right;
  color: var(--text);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}}
.v-ok {{ color: var(--tps); }}
.v-warn {{ color: var(--warn); font-weight: 600; }}
.v-crit {{ color: var(--crit); font-weight: 700; }}
.v-gpu {{ color: var(--gpu); }}
.v-cpu {{ color: var(--cpu); }}

.charts-stack {{
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin-bottom: 12px;
}}
.chart-panel {{
  border: 1px solid var(--border);
  background: var(--bg);
  padding: 11px 13px 10px;
  position: relative;
}}
.chart-panel.panel-warn {{ border-color: var(--warn); }}
.chart-panel.panel-crit {{ border-color: var(--crit); }}
.chart-head {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 6px;
}}
.chart-title-group {{
  display: flex;
  align-items: baseline;
  gap: 14px;
  flex-wrap: wrap;
}}
.chart-title {{
  color: #aaa;
  font-size: 11px;
  letter-spacing: 0.03em;
}}
.chart-readout {{
  display: flex;
  align-items: baseline;
  gap: 14px;
  flex-wrap: wrap;
  font-size: 13px;
}}
.readout-item {{
  display: inline-flex;
  align-items: baseline;
  gap: 5px;
}}
.readout-lbl {{ color: var(--muted); font-size: 11px; }}
.readout-val {{ font-weight: 600; }}
.chart-tools {{
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}}
.legend {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}}
.leg-btn {{
  appearance: none;
  background: transparent;
  border: 1px solid var(--border);
  color: var(--text);
  font: inherit;
  font-size: 11px;
  padding: 2px 7px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 5px;
}}
.leg-btn:hover {{ border-color: var(--border-hi); }}
.leg-btn.off {{ opacity: 0.35; text-decoration: line-through; }}
.swatch {{
  width: 10px;
  height: 2px;
  display: inline-block;
}}
.swatch.bar {{ height: 8px; width: 6px; }}
.swatch.dash {{ height: 0; border-top: 2px dashed currentColor; }}

.chart-subbar {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  border-top: 1px solid #1e1e1e;
  border-bottom: 1px solid #1e1e1e;
  padding: 5px 0;
  margin-bottom: 6px;
  font-size: 12px;
  color: var(--muted);
}}
.chart-subbar strong {{ color: var(--text); font-weight: 600; }}

.canvas-wrap {{
  position: relative;
  width: 100%;
  height: 230px;
  background: var(--surface);
  cursor: crosshair;
  user-select: none;
  touch-action: none;
}}
.canvas-wrap.util-wrap {{ height: 220px; }}
canvas {{
  display: block;
  width: 100%;
  height: 100%;
}}
.tooltip {{
  position: absolute;
  top: 8px;
  left: 8px;
  pointer-events: none;
  background: rgba(4, 4, 4, 0.96);
  border: 1px solid var(--border-hi);
  padding: 8px 10px;
  min-width: 224px;
  max-width: 310px;
  font-size: 12px;
  z-index: 20;
  display: none;
}}
.tooltip.show {{ display: block; }}
.tt-head {{
  display: flex;
  justify-content: space-between;
  gap: 10px;
  border-bottom: 1px solid #2b2b2b;
  padding-bottom: 4px;
  margin-bottom: 5px;
  color: var(--text);
  font-weight: 600;
}}
.tt-sub {{ color: var(--muted); font-weight: 400; font-size: 11px; }}
.tt-row {{
  display: flex;
  justify-content: space-between;
  gap: 12px;
  line-height: 1.5;
}}
.tt-k {{ color: var(--muted); white-space: nowrap; }}
.tt-v {{ text-align: right; white-space: nowrap; }}

.bottom-strip {{
  border: 1px solid var(--border);
  padding: 10px 13px;
  margin-bottom: 12px;
  font-size: 12px;
}}
.jobs-table {{
  width: 100%;
  border-collapse: collapse;
  margin-top: 6px;
}}
.jobs-table th, .jobs-table td {{
  text-align: left;
  padding: 5px 14px 5px 0;
  border-bottom: 1px solid #1d1d1d;
  white-space: nowrap;
}}
.jobs-table th {{ color: var(--muted); font-weight: 400; font-size: 11px; }}
.jobs-table td.num, .jobs-table th.num {{ text-align: right; padding-right: 14px; padding-left: 8px; }}
.jobs-table td:last-child, .jobs-table th:last-child {{ padding-right: 0; }}
.empty-note {{ color: var(--dim); }}

.footer {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  color: #777;
  font-size: 12px;
}}
</style></head><body><main>
<header class="topbar">
  <div class="title-wrap">
    <h1 id="page_title">Qwen4 / inference monitor</h1>
    <span id="state_badge" class="state-tag"><span class="dot"></span><span id="state_badge_txt">—</span></span>
  </div>
  <div class="controls">
    <div class="seg" id="win_seg" aria-label="Time window">
      <button type="button" data-win="60">1m</button>
      <button type="button" data-win="300" class="active">5m</button>
      <button type="button" data-win="900">15m</button>
    </div>
    <div class="seg" id="lang_seg" aria-label="Language">
      <button type="button" data-lang="zh">中文</button>
      <button type="button" data-lang="en">EN</button>
    </div>
  </div>
</header>

<div id="alert_bar" class="alert-bar">
  <span id="alert_msg">—</span>
  <span id="alert_rules" class="alert-rules"></span>
</div>

<div class="grid">
  <section class="card" id="card_avail">
    <h2 data-i18n="sec_availability">availability</h2>
    <dl>
      <dt data-i18n="k_state">state</dt><dd id="state">—</dd>
      <dt data-i18n="k_model">model</dt><dd id="model">—</dd>
      <dt data-i18n="k_active_queued">active / queued</dt><dd id="active_queued">—</dd>
      <dt data-i18n="k_requests">requests</dt><dd id="req_counts">—</dd>
      <dt data-i18n="k_uptime">uptime</dt><dd id="uptime">—</dd>
      <dt data-i18n="k_context">context</dt><dd id="context">—</dd>
      <dt data-i18n="k_quant_kv">quant / KV</dt><dd id="quant_kv">—</dd>
      <dt data-i18n="k_load_warm">load / warm</dt><dd id="load_warm">—</dd>
    </dl>
  </section>

  <section class="card" id="card_perf">
    <h2 data-i18n="sec_performance">performance</h2>
    <dl>
      <dt data-i18n="k_live_tps">live tok/s</dt><dd id="live_tps">—</dd>
      <dt data-i18n="k_decode">decode</dt><dd id="tps">—</dd>
      <dt data-i18n="k_ttft">TTFT</dt><dd id="ttft">—</dd>
      <dt data-i18n="k_first_text">first text</dt><dd id="first_text">—</dd>
      <dt data-i18n="k_prefill">prefill</dt><dd id="prefill">—</dd>
      <dt data-i18n="k_draft">draft accept</dt><dd id="draft_acc">—</dd>
      <dt data-i18n="k_session_gen">session output</dt><dd id="session_gen">—</dd>
      <dt data-i18n="k_session_total">session total</dt><dd id="session_total">—</dd>
    </dl>
  </section>

  <section class="card" id="card_cache">
    <h2 data-i18n="sec_cache">cache &amp; experts</h2>
    <dl>
      <dt data-i18n="k_prefix_hit">prefix hit</dt><dd id="prefix_hit">—</dd>
      <dt data-i18n="k_cached">cached tokens</dt><dd id="cached">—</dd>
      <dt data-i18n="k_expert_hit">expert hit</dt><dd id="expert_hit">—</dd>
      <dt data-i18n="k_gpu_cpu_exp">GPU / CPU exp</dt><dd id="gpu_cpu_exp">—</dd>
      <dt data-i18n="k_cpu_ms">CPU expert ms</dt><dd id="cpu_ms">—</dd>
      <dt data-i18n="k_route_stage">route / stage</dt><dd id="route_stage">—</dd>
      <dt data-i18n="k_htod">H2D traffic</dt><dd id="htod">—</dd>
      <dt data-i18n="k_ple_kv">PLE / KV mode</dt><dd id="ple_kv">—</dd>
    </dl>
  </section>

  <section class="card" id="card_hw">
    <h2 data-i18n="sec_hardware">hardware</h2>
    <dl>
      <dt data-i18n="k_gpu_use">GPU use</dt><dd id="gpu_use">—</dd>
      <dt data-i18n="k_vram">VRAM</dt><dd id="vram">—</dd>
      <dt data-i18n="k_gpu_temp">GPU temp</dt><dd id="gpu_temp">—</dd>
      <dt data-i18n="k_gpu_pwr">power / clock</dt><dd id="gpu_pwr">—</dd>
      <dt data-i18n="k_cpu_use">CPU use</dt><dd id="cpu_use">—</dd>
      <dt data-i18n="k_ram">RAM</dt><dd id="ram">—</dd>
      <dt data-i18n="k_nvme">NVMe</dt><dd id="nvme">—</dd>
      <dt data-i18n="k_nvme_io">NVMe R/W</dt><dd id="nvme_io">—</dd>
    </dl>
  </section>
</div>

<div class="charts-stack">
  <section class="chart-panel" id="panel_tps">
    <div class="chart-head">
      <div class="chart-title-group">
        <span class="chart-title" data-i18n="chart_tps_title">actual throughput (tok/s &amp; volume)</span>
        <div class="chart-readout" id="tps_readout"></div>
      </div>
      <div class="chart-tools">
        <div class="legend" id="tps_legend">
          <button type="button" class="leg-btn" data-series="tps"><span class="swatch" style="background:var(--tps)"></span><span data-i18n="leg_total_tps">total tok/s</span></button>
          <button type="button" class="leg-btn" data-series="dtps"><span class="swatch" style="background:var(--dtps)"></span><span data-i18n="leg_decode_tps">decode tok/s</span></button>
          <button type="button" class="leg-btn" data-series="vol"><span class="swatch bar" style="background:rgba(46,230,107,0.65)"></span><span data-i18n="leg_vol">tokens/tick</span></button>
        </div>
        <div class="seg" id="scale_seg">
          <button type="button" data-scale="lin" class="active">LIN</button>
          <button type="button" data-scale="log">LOG</button>
        </div>
      </div>
    </div>
    <div class="chart-subbar">
      <span id="tps_win_summary">—</span>
      <span id="tps_sess_summary">—</span>
    </div>
    <div class="canvas-wrap" id="wrap_tps">
      <canvas id="cv_tps"></canvas>
      <div class="tooltip" id="tt_tps"></div>
    </div>
  </section>

  <section class="chart-panel" id="panel_util">
    <div class="chart-head">
      <div class="chart-title-group">
        <span class="chart-title" data-i18n="chart_util_title">GPU &amp; CPU utilization (%)</span>
        <div class="chart-readout" id="util_readout"></div>
      </div>
      <div class="chart-tools">
        <div class="legend" id="util_legend">
          <button type="button" class="leg-btn" data-series="gpu"><span class="swatch" style="background:var(--gpu)"></span><span data-i18n="leg_gpu">GPU %</span></button>
          <button type="button" class="leg-btn" data-series="cpu"><span class="swatch" style="background:var(--cpu)"></span><span data-i18n="leg_cpu">CPU %</span></button>
          <button type="button" class="leg-btn" data-series="vram"><span class="swatch dash" style="color:var(--vram)"></span><span data-i18n="leg_vram">VRAM %</span></button>
          <button type="button" class="leg-btn" data-series="thresh"><span class="swatch dash" style="color:var(--crit)"></span><span data-i18n="leg_thresh">thresholds</span></button>
        </div>
      </div>
    </div>
    <div class="chart-subbar">
      <span id="util_win_summary">—</span>
      <span id="util_thresh_summary">—</span>
    </div>
    <div class="canvas-wrap util-wrap" id="wrap_util">
      <canvas id="cv_util"></canvas>
      <div class="tooltip" id="tt_util"></div>
    </div>
  </section>
</div>

<section class="bottom-strip" id="jobs_strip">
  <h2>
    <span data-i18n="sec_activity">active requests &amp; last completion</span>
    <span id="last_req_meta" style="color:var(--dim);text-transform:none"></span>
  </h2>
  <div id="jobs_body" class="empty-note">—</div>
</section>

<footer class="footer">
  <span id="stamp">waiting for metrics</span>
  <span id="engine_meta"></span>
</footer>
</main>
<script>
const DATA_PATH = {data_path_js};
const POLL_MS = {interval};
let THRESH = {thresholds_js};

const I18N = {{
  zh: {{
    title: "Qwen4 / 推理监控",
    sec_availability: "服务状态",
    sec_performance: "吞吐性能",
    sec_cache: "缓存与专家",
    sec_hardware: "硬件监控",
    sec_activity: "活跃任务与最近完成",
    k_state: "运行状态",
    k_model: "模型",
    k_active_queued: "活跃 / 排队",
    k_requests: "请求统计",
    k_uptime: "运行时长",
    k_context: "上下文窗口",
    k_quant_kv: "量化 / KV",
    k_load_warm: "加载 / 预热",
    k_live_tps: "实时速率",
    k_decode: "解码速率",
    k_ttft: "首字延迟",
    k_first_text: "首个正文",
    k_prefill: "预填充耗时",
    k_draft: "草稿采纳率",
    k_session_gen: "累计生成",
    k_session_total: "累计总吞吐",
    k_prefix_hit: "前缀命中率",
    k_cached: "复用令牌",
    k_expert_hit: "专家命中率",
    k_gpu_cpu_exp: "GPU / CPU 专家",
    k_cpu_ms: "CPU 专家耗时",
    k_route_stage: "路由 / 搬运等待",
    k_htod: "PCIe 搬运量",
    k_ple_kv: "PLE / KV 后端",
    k_gpu_use: "GPU 占用",
    k_vram: "显存占用",
    k_gpu_temp: "GPU 温度",
    k_gpu_pwr: "功耗 / 频率",
    k_cpu_use: "CPU 占用",
    k_ram: "系统内存",
    k_nvme: "磁盘空间",
    k_nvme_io: "磁盘读写",
    chart_tps_title: "实际总吞吐量走势 (tok/s 与单步令牌量)",
    chart_util_title: "GPU / CPU 占用率走势 (%)",
    leg_total_tps: "总吞吐 tok/s",
    leg_decode_tps: "解码 tok/s",
    leg_vol: "单步令牌量",
    leg_gpu: "GPU 占用",
    leg_cpu: "CPU 占用",
    leg_vram: "显存 %",
    leg_thresh: "阈值红线",
    st_ready: "就绪",
    st_generating: "推理中",
    st_warming: "预热中",
    st_loading: "加载中",
    st_idle: "空闲",
    st_failed: "故障",
    st_unready: "未就绪",
    nominal: "所有阈值正常",
    warn_prefix: "阈值预警",
    crit_prefix: "满载 / 告警",
    rules_tpl: (t) => `告警阈值: GPU≥${{t.gpu_util.crit}}% · CPU≥${{t.cpu_util.crit}}% · 显存≥${{t.vram_pct.crit}}% · 温度≥${{t.gpu_temp.crit}}°C`,
    alert_gpu_crit: (v) => `GPU 满载 ${{v}}%`,
    alert_gpu_warn: (v) => `GPU 偏高 ${{v}}%`,
    alert_cpu_crit: (v) => `CPU 满载 ${{v}}%`,
    alert_cpu_warn: (v) => `CPU 偏高 ${{v}}%`,
    alert_vram_crit: (v) => `显存告急 ${{v}}%`,
    alert_vram_warn: (v) => `显存偏高 ${{v}}%`,
    alert_ram_crit: (v) => `内存满载 ${{v}}%`,
    alert_ram_warn: (v) => `内存偏高 ${{v}}%`,
    alert_temp_crit: (v) => `GPU 过热 ${{v}}°C`,
    alert_temp_warn: (v) => `GPU 温度偏高 ${{v}}°C`,
    alert_nvme_crit: (v) => `磁盘满载 ${{v}}%`,
    alert_nvme_warn: (v) => `磁盘偏高 ${{v}}%`,
    alert_unready: "推理引擎未就绪",
    win_tps_summary: (dur, tot, gen, pre, avg, peak) =>
      `窗口 ${{dur}} 吞吐 <strong>${{tot}} tok</strong>（生成 ${{gen}} · 预填充 ${{pre}}）· 处理均速 <strong>${{avg}} tok/s</strong> · 峰值 <strong>${{peak}} tok/s</strong>`,
    sess_tps_summary: (up, tot, cached) =>
      `开机 ${{up}} 累计 <strong>${{tot}} tok</strong> · 缓存复用 ${{cached}}`,
    util_win_summary: (dur, gAvg, gMax, cAvg, cMax) =>
      `窗口 ${{dur}}: GPU 均值 <strong>${{gAvg}}</strong> / 峰值 <strong>${{gMax}}</strong> · CPU 均值 <strong>${{cAvg}}</strong> / 峰值 <strong>${{cMax}}</strong>`,
    util_thresh_line: (t) => `黄线预警: CPU ${{t.cpu_util.warn}}% / GPU ${{t.gpu_util.warn}}% · 红线满载: ${{t.gpu_util.crit}}%`,
    rd_total: "总吞吐",
    rd_decode: "解码",
    rd_slice: "本周期",
    rd_gpu: "GPU",
    rd_cpu: "CPU",
    rd_vram: "显存",
    rd_temp: "温度",
    tt_offset: (s) => `距起点 +${{s}}`,
    tt_total_tps: "实际总吞吐",
    tt_decode_tps: "解码吞吐",
    tt_slice_tok: (dt) => `本周期 (${{dt}}s)`,
    tt_slice_split: "生成 / 预填充",
    tt_win_cum: (dur) => `累计处理 (${{dur}})`,
    tt_win_avg: "处理均速",
    tt_sess_cum: "开机累计总令牌",
    tt_active: "活跃请求数",
    tt_gpu: "GPU 占用",
    tt_cpu: "CPU 占用",
    tt_vram: "显存占用",
    tt_ram: "内存占用",
    tt_temp: "GPU 温度",
    tag_full: "满载",
    tag_warn: "偏高",
    no_active: "当前无进行中的推理请求",
    col_req: "请求",
    col_slot: "槽位",
    col_phase: "阶段",
    col_prompt: "输入",
    col_prefill: "已预填充",
    col_gen: "已生成",
    col_effort: "思考强度",
    col_elapsed: "耗时",
    last_req_tpl: (l) => `最近完成: 输入 ${{l.in}} / 复用 ${{l.cached}} / 输出 ${{l.out}} tok · ${{l.sec}}s · ${{l.fin}}`,
    updated: (t) => `更新于 ${{t}}`,
    waiting: "等待指标数据…",
    unavailable: "指标获取失败",
    collecting: "正在采集时间序列…",
    ok_short: "成功",
    err_short: "失败",
    cancel_short: "取消",
    crit_axis: "满载 95%",
    warn_axis: "预警 85%",
  }},
  en: {{
    title: "Qwen4 / inference monitor",
    sec_availability: "availability",
    sec_performance: "performance",
    sec_cache: "cache & experts",
    sec_hardware: "hardware",
    sec_activity: "active requests & last completion",
    k_state: "state",
    k_model: "model",
    k_active_queued: "active / queued",
    k_requests: "requests",
    k_uptime: "uptime",
    k_context: "context",
    k_quant_kv: "quant / KV",
    k_load_warm: "load / warm",
    k_live_tps: "live tok/s",
    k_decode: "decode",
    k_ttft: "TTFT",
    k_first_text: "first text",
    k_prefill: "prefill",
    k_draft: "draft accept",
    k_session_gen: "session output",
    k_session_total: "session total",
    k_prefix_hit: "prefix hit",
    k_cached: "cached tokens",
    k_expert_hit: "expert hit",
    k_gpu_cpu_exp: "GPU / CPU exp",
    k_cpu_ms: "CPU expert ms",
    k_route_stage: "route / stage",
    k_htod: "H2D traffic",
    k_ple_kv: "PLE / KV mode",
    k_gpu_use: "GPU use",
    k_vram: "VRAM",
    k_gpu_temp: "GPU temp",
    k_gpu_pwr: "power / clock",
    k_cpu_use: "CPU use",
    k_ram: "RAM",
    k_nvme: "NVMe",
    k_nvme_io: "NVMe R/W",
    chart_tps_title: "ACTUAL TOTAL THROUGHPUT (tok/s & volume)",
    chart_util_title: "GPU & CPU UTILIZATION (%)",
    leg_total_tps: "total tok/s",
    leg_decode_tps: "decode tok/s",
    leg_vol: "tokens/tick",
    leg_gpu: "GPU %",
    leg_cpu: "CPU %",
    leg_vram: "VRAM %",
    leg_thresh: "thresholds",
    st_ready: "ready",
    st_generating: "generating",
    st_warming: "warming",
    st_loading: "loading",
    st_idle: "idle",
    st_failed: "failed",
    st_unready: "unready",
    nominal: "All thresholds nominal",
    warn_prefix: "WARNING",
    crit_prefix: "SATURATED / CRITICAL",
    rules_tpl: (t) => `Crit: GPU≥${{t.gpu_util.crit}}% · CPU≥${{t.cpu_util.crit}}% · VRAM≥${{t.vram_pct.crit}}% · Temp≥${{t.gpu_temp.crit}}°C`,
    alert_gpu_crit: (v) => `GPU FULL ${{v}}%`,
    alert_gpu_warn: (v) => `GPU high ${{v}}%`,
    alert_cpu_crit: (v) => `CPU FULL ${{v}}%`,
    alert_cpu_warn: (v) => `CPU high ${{v}}%`,
    alert_vram_crit: (v) => `VRAM CRIT ${{v}}%`,
    alert_vram_warn: (v) => `VRAM high ${{v}}%`,
    alert_ram_crit: (v) => `RAM FULL ${{v}}%`,
    alert_ram_warn: (v) => `RAM high ${{v}}%`,
    alert_temp_crit: (v) => `GPU OVERHEAT ${{v}}°C`,
    alert_temp_warn: (v) => `GPU warm ${{v}}°C`,
    alert_nvme_crit: (v) => `NVMe FULL ${{v}}%`,
    alert_nvme_warn: (v) => `NVMe high ${{v}}%`,
    alert_unready: "Engine unready",
    win_tps_summary: (dur, tot, gen, pre, avg, peak) =>
      `Window ${{dur}}: <strong>${{tot}} tok</strong> (gen ${{gen}} · prefill ${{pre}}) · active avg <strong>${{avg}} tok/s</strong> · peak <strong>${{peak}} tok/s</strong>`,
    sess_tps_summary: (up, tot, cached) =>
      `Uptime ${{up}}: <strong>${{tot}} tok</strong> · prefix cached ${{cached}}`,
    util_win_summary: (dur, gAvg, gMax, cAvg, cMax) =>
      `Window ${{dur}}: GPU avg <strong>${{gAvg}}</strong> / max <strong>${{gMax}}</strong> · CPU avg <strong>${{cAvg}}</strong> / max <strong>${{cMax}}</strong>`,
    util_thresh_line: (t) => `Warn: CPU ${{t.cpu_util.warn}}% / GPU ${{t.gpu_util.warn}}% · Crit redline: ${{t.gpu_util.crit}}%`,
    rd_total: "total",
    rd_decode: "decode",
    rd_slice: "slice",
    rd_gpu: "GPU",
    rd_cpu: "CPU",
    rd_vram: "VRAM",
    rd_temp: "temp",
    tt_offset: (s) => `+${{s}} from start`,
    tt_total_tps: "actual total",
    tt_decode_tps: "decode rate",
    tt_slice_tok: (dt) => `this slice (${{dt}}s)`,
    tt_slice_split: "gen / prefill",
    tt_win_cum: (dur) => `active time (${{dur}})`,
    tt_win_avg: "active avg to pt",
    tt_sess_cum: "session total",
    tt_active: "active reqs",
    tt_gpu: "GPU util",
    tt_cpu: "CPU util",
    tt_vram: "VRAM util",
    tt_ram: "RAM util",
    tt_temp: "GPU temp",
    tag_full: "FULL",
    tag_warn: "WARN",
    no_active: "No active inference requests",
    col_req: "req",
    col_slot: "slot",
    col_phase: "phase",
    col_prompt: "prompt",
    col_prefill: "prefilled",
    col_gen: "generated",
    col_effort: "effort",
    col_elapsed: "elapsed",
    last_req_tpl: (l) => `Last: in ${{l.in}} / cached ${{l.cached}} / out ${{l.out}} tok · ${{l.sec}}s · ${{l.fin}}`,
    updated: (t) => `updated ${{t}}`,
    waiting: "waiting for metrics",
    unavailable: "metrics unavailable",
    collecting: "collecting samples...",
    ok_short: "ok",
    err_short: "err",
    cancel_short: "cnl",
    crit_axis: "CRIT 95%",
    warn_axis: "WARN 85%",
  }},
}};

const UI = {{
  lang: (() => {{
    try {{
      const saved = localStorage.getItem("qwen4_mon_lang");
      if (saved === "zh" || saved === "en") return saved;
    }} catch (_e) {{}}
    return (navigator.language || "").toLowerCase().startsWith("zh") ? "zh" : "en";
  }})(),
  windowSec: 300,
  tpsScale: "lin",
  show: {{ tps: true, dtps: true, vol: true, gpu: true, cpu: true, vram: false, thresh: true }},
  hoverIdx: null,
  hoverPane: null,
  lastData: null,
  slicePts: [],
}};

const t = () => I18N[UI.lang] || I18N.en;
const $ = (id) => document.getElementById(id);
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const fmtNum = (v, dec = 0) => !isNum(v) ? "—" : v.toLocaleString("en-US", {{ minimumFractionDigits: dec, maximumFractionDigits: dec }});
const fmtUnit = (v, unit = "", dec = null) => !isNum(v) ? "—" : `${{dec === null ? v : v.toFixed(dec)}}${{unit}}`;
const fmtPct01 = (v) => !isNum(v) ? "—" : `${{(100 * v).toFixed(1)}}%`;
const fmtTok = (n) => {{
  if (!isNum(n)) return "—";
  if (n >= 1e6) return `${{(n / 1e6).toFixed(2)}}M`;
  if (n >= 1e5) return `${{(n / 1e3).toFixed(1)}}K`;
  return Math.round(n).toLocaleString("en-US");
}};
const fmtCtx = (n) => {{
  if (!isNum(n)) return "—";
  if (n >= 1048576) return `${{(n / 1048576).toFixed(n % 1048576 ? 1 : 0)}}M`;
  if (n >= 1024) return `${{Math.round(n / 1024)}}K`;
  return String(n);
}};
const fmtDur = (sec) => {{
  if (!isNum(sec) || sec < 0) return "0s";
  const s = Math.round(sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return `${{h}}h ${{String(m).padStart(2, "0")}}m`;
  if (m > 0) return `${{m}}m ${{String(r).padStart(2, "0")}}s`;
  return `${{r}}s`;
}};
const fmtClock = (epochSec) => {{
  const d = new Date(epochSec * 1000);
  return `${{String(d.getHours()).padStart(2, "0")}}:${{String(d.getMinutes()).padStart(2, "0")}}:${{String(d.getSeconds()).padStart(2, "0")}}`;
}};
const fmtBytes = (b) => {{
  if (!isNum(b)) return "—";
  if (b >= 1073741824) return `${{(b / 1073741824).toFixed(2)}} GiB`;
  if (b >= 1048576) return `${{(b / 1048576).toFixed(1)}} MiB`;
  if (b >= 1024) return `${{(b / 1024).toFixed(0)}} KiB`;
  return `${{b}} B`;
}};
function levelOf(val, rule) {{
  if (!isNum(val) || !rule) return "ok";
  if (val >= rule.crit) return "crit";
  if (val >= rule.warn) return "warn";
  return "ok";
}}
function setCell(id, text, cls = "") {{
  const el = $(id);
  if (!el) return;
  el.textContent = text;
  el.className = cls;
}}

function applyI18n() {{
  const L = t();
  document.documentElement.lang = UI.lang === "zh" ? "zh-CN" : "en";
  $("page_title").textContent = L.title;
  document.querySelectorAll("[data-i18n]").forEach((el) => {{
    const key = el.getAttribute("data-i18n");
    if (L[key]) el.textContent = L[key];
  }});
  $("lang_seg").querySelectorAll("button").forEach((b) => {{
    b.classList.toggle("active", b.dataset.lang === UI.lang);
  }});
  $("win_seg").querySelectorAll("button").forEach((b) => {{
    b.classList.toggle("active", Number(b.dataset.win) === UI.windowSec);
  }});
  $("scale_seg").querySelectorAll("button").forEach((b) => {{
    b.classList.toggle("active", b.dataset.scale === UI.tpsScale);
  }});
  document.querySelectorAll(".leg-btn").forEach((b) => {{
    b.classList.toggle("off", !UI.show[b.dataset.series]);
  }});
  if (UI.lastData) renderAll(UI.lastData);
}}

function filterWindow(allPts) {{
  if (!allPts || !allPts.length) return [];
  const latest = allPts[allPts.length - 1].t;
  const cutoff = latest - UI.windowSec;
  const sub = allPts.filter((p) => p.t > cutoff);
  return sub.length ? sub : [allPts[allPts.length - 1]];
}}

function renderCards(d) {{
  const L = t();
  const av = d.availability || {{}};
  const rq = d.requests || {{}};
  const pf = d.performance || {{}};
  const ex = d.experts || {{}};
  const hw = d.hardware || {{}};
  const rt = d.runtime || {{}};
  const tp = d.throughput || {{}};
  const g = hw.gpu || {{}};
  const n = hw.nvme || {{}};

  const rawState = av.ready ? (av.state || "ready") : (av.state === "failed" ? "failed" : "unready");
  const stateLabel = L["st_" + rawState] || rawState;
  const stateCls = rawState === "failed" || rawState === "unready" ? "v-crit" : (rawState === "generating" ? "v-gpu" : (rawState === "ready" ? "v-ok" : "v-warn"));
  setCell("state", stateLabel, stateCls);
  setCell("model", d.model || "—");
  setCell("active_queued", `${{rq.active ?? 0}} / ${{rq.queued ?? 0}} (${{rq.slots ?? 0}})`, (rq.queued > 0 ? "v-warn" : ""));
  setCell("req_counts", `${{rq.success ?? 0}} ${{L.ok_short}} · ${{rq.failed ?? 0}} ${{L.err_short}} · ${{rq.canceled ?? 0}} ${{L.cancel_short}}`, (rq.failed > 0 ? "v-warn" : ""));
  setCell("uptime", fmtDur(av.uptime_seconds));
  setCell("context", fmtCtx(rt.max_context));
  setCell("quant_kv", `${{rt.quantization || "—"}} / ${{rt.kv_format || "—"}}`);
  const lw = (isNum(av.load_seconds) || isNum(av.warm_seconds)) ? `${{fmtUnit(av.load_seconds, "s", 1)}} / ${{fmtUnit(av.warm_seconds, "s", 1)}}` : "—";
  setCell("load_warm", lw);

  setCell("live_tps", fmtUnit(pf.live_tps, " tok/s", 1), isNum(pf.live_tps) && pf.live_tps > 0 ? "v-ok" : "");
  setCell("tps", fmtUnit(pf.decode_tps, " tok/s", 1));
  setCell("ttft", fmtUnit(pf.ttft_seconds, " s", 3));
  setCell("first_text", fmtUnit(pf.first_text_seconds, " s", 3));
  setCell("prefill", fmtUnit(pf.prefill_ms, " ms", 1));
  const draftStr = isNum(pf.draft_accept_rate) ? `${{(100 * pf.draft_accept_rate).toFixed(1)}}% (${{ex.draft_accepted}}/${{ex.draft_offered}})` : "—";
  setCell("draft_acc", draftStr);
  setCell("session_gen", `${{fmtTok(tp.session_generated_tokens)}} tok`);
  setCell("session_total", `${{fmtTok(tp.session_total_tokens)}} tok`);

  setCell("prefix_hit", fmtPct01(pf.prefix_hit_rate));
  setCell("cached", pf.cached_tokens == null ? "—" : `${{fmtTok(pf.cached_tokens)}} (${{fmtTok(tp.session_cached_tokens)}})`);
  setCell("expert_hit", fmtPct01(ex.cache_hit_rate));
  const expStr = (ex.gpu_experts != null || ex.cpu_experts != null) ? `${{fmtTok(ex.gpu_experts ?? 0)}} / ${{fmtTok(ex.cpu_experts ?? 0)}}` : "—";
  setCell("gpu_cpu_exp", expStr);
  setCell("cpu_ms", fmtUnit(ex.cpu_ms, " ms", 1));
  const rsStr = (isNum(ex.route_wait_ms) || isNum(ex.stage_wait_ms)) ? `${{fmtUnit(ex.route_wait_ms ?? 0, "", 1)}} / ${{fmtUnit(ex.stage_wait_ms ?? 0, " ms", 1)}}` : "—";
  setCell("route_stage", rsStr);
  setCell("htod", fmtBytes(ex.htod_bytes));
  const kvShort = (rt.kv_backing || "").includes("block") ? "blk-4096" : (rt.kv_backing ? "vmm" : "—");
  setCell("ple_kv", `${{rt.ple || "—"}} / ${{kvShort}}`);

  const gpuLvl = levelOf(g.utilization_percent, THRESH.gpu_util);
  const vramPct = isNum(g.memory_percent) ? g.memory_percent : (isNum(g.memory_used_mib) && g.memory_total_mib > 0 ? +(100 * g.memory_used_mib / g.memory_total_mib).toFixed(1) : null);
  const vramLvl = levelOf(vramPct, THRESH.vram_pct);
  const tempLvl = levelOf(g.temperature_c, THRESH.gpu_temp);
  const cpuLvl = levelOf(hw.cpu_percent, THRESH.cpu_util);
  const ramLvl = levelOf(hw.ram_percent, THRESH.ram_pct);
  const nvmeLvl = levelOf(n.percent, THRESH.nvme_pct);

  const lvlCls = (l) => l === "crit" ? "v-crit" : (l === "warn" ? "v-warn" : "");
  setCell("gpu_use", fmtUnit(g.utilization_percent, "%", 0), lvlCls(gpuLvl));
  setCell("vram", g.memory_used_mib == null ? "—" : `${{Math.round(g.memory_used_mib)}}/${{Math.round(g.memory_total_mib)}} MiB (${{vramPct ?? "—"}}%)`, lvlCls(vramLvl));
  setCell("gpu_temp", fmtUnit(g.temperature_c, " °C", 1), lvlCls(tempLvl));
  const pwrParts = [];
  if (isNum(g.power_draw_w)) pwrParts.push(`${{g.power_draw_w.toFixed(1)}}W`);
  if (isNum(g.clock_graphics_mhz)) pwrParts.push(`${{Math.round(g.clock_graphics_mhz)}}MHz`);
  setCell("gpu_pwr", pwrParts.length ? pwrParts.join(" · ") : "—");
  setCell("cpu_use", fmtUnit(hw.cpu_percent, "%", 1), lvlCls(cpuLvl));
  setCell("ram", hw.ram_percent == null ? "—" : `${{hw.ram_used_gib ?? "—"}}/${{hw.ram_total_gib ?? "—"}} GiB (${{hw.ram_percent}}%)`, lvlCls(ramLvl));
  setCell("nvme", n.percent == null ? "—" : `${{n.percent}}% (${{n.used_gib}}/${{n.total_gib}} GiB)`, lvlCls(nvmeLvl));
  setCell("nvme_io", n.read_mib_s == null ? "—" : `${{n.read_mib_s}} / ${{n.write_mib_s}} MiB/s`);

  // Threshold alert aggregation
  const alerts = [];
  let maxSev = "ok";
  const pushAlert = (sev, msg) => {{
    alerts.push(msg);
    if (sev === "crit") maxSev = "crit";
    else if (sev === "warn" && maxSev !== "crit") maxSev = "warn";
  }};
  if (!av.ready) pushAlert("crit", L.alert_unready);
  if (gpuLvl === "crit") pushAlert("crit", L.alert_gpu_crit(g.utilization_percent.toFixed(0)));
  else if (gpuLvl === "warn") pushAlert("warn", L.alert_gpu_warn(g.utilization_percent.toFixed(0)));
  if (cpuLvl === "crit") pushAlert("crit", L.alert_cpu_crit(hw.cpu_percent.toFixed(1)));
  else if (cpuLvl === "warn") pushAlert("warn", L.alert_cpu_warn(hw.cpu_percent.toFixed(1)));
  if (vramLvl === "crit") pushAlert("crit", L.alert_vram_crit(vramPct.toFixed(1)));
  else if (vramLvl === "warn") pushAlert("warn", L.alert_vram_warn(vramPct.toFixed(1)));
  if (tempLvl === "crit") pushAlert("crit", L.alert_temp_crit(g.temperature_c.toFixed(1)));
  else if (tempLvl === "warn") pushAlert("warn", L.alert_temp_warn(g.temperature_c.toFixed(1)));
  if (ramLvl === "crit") pushAlert("crit", L.alert_ram_crit(hw.ram_percent.toFixed(1)));
  else if (ramLvl === "warn") pushAlert("warn", L.alert_ram_warn(hw.ram_percent.toFixed(1)));
  if (nvmeLvl === "crit") pushAlert("crit", L.alert_nvme_crit(n.percent.toFixed(1)));
  else if (nvmeLvl === "warn") pushAlert("warn", L.alert_nvme_warn(n.percent.toFixed(1)));

  const badge = $("state_badge");
  const badgeCls = maxSev === "crit" ? "crit" : (maxSev === "warn" ? "warn" : (rawState === "generating" ? "busy" : "ok"));
  badge.className = "state-tag " + badgeCls;
  $("state_badge_txt").textContent = stateLabel;

  const bar = $("alert_bar");
  bar.className = "alert-bar" + (maxSev === "ok" ? "" : " " + maxSev);
  if (maxSev === "ok") {{
    $("alert_msg").textContent = `[OK] ${{L.nominal}}`;
  }} else {{
    const pfx = maxSev === "crit" ? L.crit_prefix : L.warn_prefix;
    $("alert_msg").textContent = `[!] ${{pfx}}: ${{alerts.join(" · ")}}`;
  }}
  $("alert_rules").textContent = L.rules_tpl(THRESH);

  const hwSev = [gpuLvl, vramLvl, tempLvl, cpuLvl, ramLvl, nvmeLvl].includes("crit") ? "crit"
    : ([gpuLvl, vramLvl, tempLvl, cpuLvl, ramLvl, nvmeLvl].includes("warn") ? "warn" : "ok");
  $("card_hw").className = "card" + (hwSev !== "ok" ? " card-" + hwSev : "");
  $("card_avail").className = "card" + (!av.ready ? " card-crit" : "");
  const utilSev = [gpuLvl, cpuLvl, vramLvl].includes("crit") ? "crit"
    : ([gpuLvl, cpuLvl, vramLvl].includes("warn") ? "warn" : "ok");
  $("panel_util").className = "chart-panel" + (utilSev !== "ok" ? " panel-" + utilSev : "");

  // Active jobs & last request
  if (pf.last_input_tokens != null) {{
    $("last_req_meta").textContent = L.last_req_tpl({{
      in: fmtTok(pf.last_input_tokens),
      cached: fmtTok(pf.cached_tokens ?? 0),
      out: fmtTok(pf.last_output_tokens ?? 0),
      sec: fmtUnit(pf.last_seconds, "", 2),
      fin: pf.last_finish || "—",
    }});
  }} else {{
    $("last_req_meta").textContent = "";
  }}
  const jobs = Array.isArray(d.active_jobs) ? d.active_jobs : [];
  const jb = $("jobs_body");
  if (!jobs.length) {{
    jb.className = "empty-note";
    jb.textContent = L.no_active;
  }} else {{
    jb.className = "";
    const tbl = document.createElement("table");
    tbl.className = "jobs-table";
    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    [[L.col_req, ""], [L.col_slot, ""], [L.col_phase, ""], [L.col_prompt, "num"], [L.col_prefill, "num"], [L.col_gen, "num"], [L.col_effort, ""], [L.col_elapsed, "num"]].forEach(([txt, cls]) => {{
      const th = document.createElement("th");
      th.textContent = txt;
      if (cls) th.className = cls;
      hr.appendChild(th);
    }});
    thead.appendChild(hr);
    tbl.appendChild(thead);
    const tbody = document.createElement("tbody");
    jobs.forEach((j) => {{
      const tr = document.createElement("tr");
      const vals = [
        [`#${{j.request ?? "—"}}`, ""],
        [j.slot == null ? "—" : String(j.slot), ""],
        [j.phase || "—", ""],
        [fmtTok(j.input_tokens), "num"],
        [fmtTok(j.prefilled), "num"],
        [fmtTok(j.generated), "num"],
        [j.effort || "default", ""],
        [fmtUnit(j.elapsed_seconds, "s", 1), "num"],
      ];
      vals.forEach(([v, cls]) => {{
        const td = document.createElement("td");
        td.textContent = v;
        if (cls) td.className = cls;
        tr.appendChild(td);
      }});
      tbody.appendChild(tr);
    }});
    tbl.appendChild(tbody);
    jb.replaceChildren(tbl);
  }}

  const metaParts = [];
  if (g.name) metaParts.push(g.name);
  if (rt.engine) metaParts.push(rt.engine);
  if (rt.engine_revision) metaParts.push(String(rt.engine_revision).slice(0, 8));
  metaParts.push(`${{POLL_MS}}ms`);
  $("engine_meta").textContent = metaParts.join(" · ");
  $("stamp").textContent = L.updated(fmtClock(d.timestamp || Date.now() / 1000));
}}

function setupCanvas(cv) {{
  const rect = cv.getBoundingClientRect();
  const dpr = Math.max(1, Math.min(3, window.devicePixelRatio || 1));
  const w = Math.max(100, Math.round(rect.width));
  const h = Math.max(100, Math.round(rect.height));
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {{
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
  }}
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return {{ ctx, w, h }};
}}

function niceCeil(val) {{
  if (!isNum(val) || val <= 0) return 100;
  const exp = Math.pow(10, Math.floor(Math.log10(val)));
  const frac = val / exp;
  const nice = frac <= 1 ? 1 : frac <= 1.2 ? 1.2 : frac <= 1.5 ? 1.5 : frac <= 2 ? 2 : frac <= 2.5 ? 2.5 : frac <= 3 ? 3 : frac <= 4 ? 4 : frac <= 5 ? 5 : frac <= 6 ? 6 : frac <= 8 ? 8 : 10;
  return nice * exp;
}}

function buildReadout(container, items) {{
  container.replaceChildren();
  items.forEach(([lbl, val, color]) => {{
    const span = document.createElement("span");
    span.className = "readout-item";
    const k = document.createElement("span");
    k.className = "readout-lbl";
    k.textContent = lbl;
    const v = document.createElement("span");
    v.className = "readout-val";
    v.textContent = val;
    if (color) v.style.color = color;
    span.appendChild(k);
    span.appendChild(v);
    container.appendChild(span);
  }});
}}

function drawRightTag(ctx, xRight, y, text, bg, fg = "#000", gutterW = 64) {{
  ctx.save();
  ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
  const padX = 5;
  const th = 16;
  const boxX = xRight + 1;
  const boxY = Math.round(y - th / 2);
  const bw = Math.max(54, gutterW - 2);
  ctx.fillStyle = "#000";
  ctx.fillRect(boxX, boxY - 2, bw, th + 4);
  ctx.fillStyle = bg;
  ctx.fillRect(boxX, boxY, bw, th);
  ctx.fillStyle = fg;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(text, boxX + padX, boxY + th / 2 + 0.5);
  ctx.restore();
}}

function drawXTimeTag(ctx, cx, yBottom, text, xMin, xMax) {{
  ctx.save();
  ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
  const tw = Math.ceil(ctx.measureText(text).width) + 10;
  const th = 17;
  const bx = Math.max(xMin, Math.min(xMax - tw, Math.round(cx - tw / 2)));
  const by = Math.round(yBottom + 2);
  ctx.fillStyle = "#181818";
  ctx.fillRect(bx, by, tw, th);
  ctx.strokeStyle = "#666";
  ctx.lineWidth = 1;
  ctx.strokeRect(bx + 0.5, by + 0.5, tw - 1, th - 1);
  ctx.fillStyle = "#eee";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, bx + tw / 2, by + th / 2 + 0.5);
  ctx.restore();
}}

function drawSegmentedThresholdLine(ctx, coords, baseColor, warnVal, critVal, dashed = false) {{
  if (coords.length < 2) return;
  const colorFor = (v) => (critVal != null && v >= critVal) ? "#ff3b3b" : ((warnVal != null && v >= warnVal) ? "#f59e0b" : baseColor);
  ctx.save();
  ctx.lineWidth = dashed ? 1.5 : 2.1;
  ctx.lineJoin = "miter";
  ctx.lineCap = "butt";
  if (dashed) ctx.setLineDash([4, 3]);

  const cuts = [];
  if (warnVal != null) cuts.push(warnVal);
  if (critVal != null) cuts.push(critVal);

  for (let i = 0; i < coords.length - 1; i++) {{
    const a = coords[i];
    const b = coords[i + 1];
    if (!a || !b) continue;
    const pts = [[a.x, a.y, a.v]];
    const dv = b.v - a.v;
    if (Math.abs(dv) > 1e-6) {{
      const cross = [];
      for (const c of cuts) {{
        const frac = (c - a.v) / dv;
        if (frac > 0 && frac < 1) {{
          cross.push([frac, a.x + (b.x - a.x) * frac, a.y + (b.y - a.y) * frac, c]);
        }}
      }}
      cross.sort((p, q) => p[0] - q[0]);
      for (const [, cx, cy, cv] of cross) pts.push([cx, cy, cv]);
    }}
    pts.push([b.x, b.y, b.v]);
    for (let k = 0; k < pts.length - 1; k++) {{
      const [x1, y1, v1] = pts[k];
      const [x2, y2, v2] = pts[k + 1];
      ctx.beginPath();
      ctx.strokeStyle = colorFor(0.5 * (v1 + v2));
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }}
  }}
  ctx.restore();
}}

function chartGeometry(w, h) {{
  const padL = 10, padR = 66, padT = 12, padB = 24;
  return {{ padL, padR, padT, padB, plotW: Math.max(20, w - padL - padR), plotH: Math.max(20, h - padT - padB) }};
}}

function xForIndex(i, n, g) {{
  if (n <= 1) return g.padL + g.plotW;
  return g.padL + (i / (n - 1)) * g.plotW;
}}

function drawGridAndXAxis(ctx, pts, g, w, h) {{
  ctx.save();
  ctx.strokeStyle = "#171717";
  ctx.lineWidth = 1;
  const n = pts.length;
  const cols = Math.min(8, Math.max(3, Math.floor(g.plotW / 140)));
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = "#6e6e6e";
  ctx.textBaseline = "top";
  for (let c = 0; c <= cols; c++) {{
    const x = Math.round(g.padL + (c / cols) * g.plotW) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, g.padT);
    ctx.lineTo(x, g.padT + g.plotH);
    ctx.stroke();
    if (n > 0) {{
      const idx = n === 1 ? 0 : Math.min(n - 1, Math.round((c / cols) * (n - 1)));
      const lbl = fmtClock(pts[idx].t);
      ctx.textAlign = c === 0 ? "left" : (c === cols ? "right" : "center");
      ctx.fillText(lbl, x, g.padT + g.plotH + 6);
    }}
  }}
  // Right axis separator & bottom axis line
  ctx.strokeStyle = "#2b2b2b";
  ctx.beginPath();
  ctx.moveTo(g.padL, g.padT + g.plotH + 0.5);
  ctx.lineTo(g.padL + g.plotW, g.padT + g.plotH + 0.5);
  ctx.moveTo(g.padL + g.plotW + 0.5, g.padT);
  ctx.lineTo(g.padL + g.plotW + 0.5, g.padT + g.plotH);
  ctx.stroke();
  ctx.restore();
}}

function drawThroughputChart(pts, d) {{
  const L = t();
  const cv = $("cv_tps");
  const {{ ctx, w, h }} = setupCanvas(cv);
  const g = chartGeometry(w, h);
  ctx.clearRect(0, 0, w, h);

  // Window summaries ("多久吞吐了多少")
  const tp = d.throughput || {{}};
  const winTok = pts.reduce((a, p) => a + (p.tok || 0), 0);
  const winGen = pts.reduce((a, p) => a + (p.gtok || 0), 0);
  const winPre = pts.reduce((a, p) => a + (p.ptok || 0), 0);
  let winDur = pts.reduce((a, p) => a + (p.dt > 0 ? p.dt : 0), 0);
  if (winDur <= 0 && pts.length >= 2) winDur = Math.max(0, pts[pts.length - 1].t - pts[0].t);
  const busy = pts.reduce((a, p) => a + (p.active_dt || 0), 0);
  const winAvg = busy > 0 ? (winTok / busy) : 0;
  const winPeak = pts.reduce((m, p) => Math.max(m, p.tps || 0), 0);
  $("tps_win_summary").innerHTML = L.win_tps_summary(
    fmtDur(winDur), fmtTok(winTok), fmtTok(winGen), fmtTok(winPre), winAvg.toFixed(1), winPeak.toFixed(1)
  );
  $("tps_sess_summary").innerHTML = L.sess_tps_summary(
    fmtDur(tp.uptime_seconds ?? 0), fmtTok(tp.session_total_tokens ?? 0), fmtTok(tp.session_cached_tokens ?? 0)
  );

  const focusIdx = UI.hoverIdx != null && UI.hoverIdx < pts.length ? UI.hoverIdx : (pts.length ? pts.length - 1 : null);
  const fp = focusIdx != null ? pts[focusIdx] : null;
  buildReadout($("tps_readout"), fp ? [
    [L.rd_total, `${{fp.tps.toFixed(1)}} tok/s`, "#2ee66b"],
    [L.rd_decode, `${{fp.dtps.toFixed(1)}} tok/s`, "#38bdf8"],
    [L.rd_slice, `+${{fmtTok(fp.tok)}} tok`, "#cccccc"],
  ] : [[L.rd_total, "—", "#888"]]);

  drawGridAndXAxis(ctx, pts, g, w, h);

  // Compute Y scale
  let maxVal = 0;
  for (const p of pts) {{
    if (UI.show.tps) maxVal = Math.max(maxVal, p.tps || 0);
    if (UI.show.dtps) maxVal = Math.max(maxVal, p.dtps || 0);
  }}
  const yMax = niceCeil(Math.max(maxVal * 1.15, 20));
  const isLog = UI.tpsScale === "log";
  const yFor = (v) => {{
    const clamped = Math.max(0, v || 0);
    const norm = isLog ? (Math.log10(1 + clamped) / Math.log10(1 + yMax)) : (clamped / yMax);
    return g.padT + g.plotH * (1 - Math.max(0, Math.min(1, norm)));
  }};

  // Horizontal grid + Y ticks (deconflicted vertically in LOG mode)
  const rawTicks = isLog
    ? [0, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000].filter((v) => v <= yMax)
    : [0, 0.25, 0.5, 0.75, 1].map((f) => f * yMax);
  if (isLog && rawTicks[rawTicks.length - 1] < yMax) rawTicks.push(yMax);
  const yTicks = [];
  let lastTickY = Infinity;
  for (const tv of rawTicks) {{
    const py = yFor(tv);
    if (tv === yMax && yTicks.length && Math.abs(lastTickY - py) < 20) {{
      yTicks[yTicks.length - 1] = tv;
      lastTickY = py;
    }} else if (Math.abs(lastTickY - py) >= 22 || tv === 0) {{
      yTicks.push(tv);
      lastTickY = py;
    }}
  }}
  ctx.save();
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  for (const tv of yTicks) {{
    const y = Math.round(yFor(tv)) + 0.5;
    ctx.strokeStyle = "#1b1b1b";
    ctx.beginPath();
    ctx.moveTo(g.padL, y);
    ctx.lineTo(g.padL + g.plotW, y);
    ctx.stroke();
    ctx.fillStyle = "#7a7a7a";
    const lbl = tv >= 1000 ? `${{(tv / 1000).toFixed(tv % 1000 ? 1 : 0)}}k` : String(Math.round(tv));
    ctx.fillText(lbl, g.padL + g.plotW + 6, y);
  }}
  ctx.restore();

  if (!pts.length) {{
    ctx.fillStyle = "#555";
    ctx.textAlign = "center";
    ctx.fillText(L.collecting, g.padL + g.plotW / 2, g.padT + g.plotH / 2);
    return;
  }}

  const n = pts.length;

  // Stock-style bottom token volume histogram (decode green + prefill cyan)
  if (UI.show.vol) {{
    const maxTok = Math.max(1, ...pts.map((p) => p.tok || 0));
    const volMaxH = g.plotH * 0.24;
    const barW = Math.max(2, Math.min(12, Math.floor((g.plotW / Math.max(n, 1)) * 0.65)));
    ctx.save();
    for (let i = 0; i < n; i++) {{
      const p = pts[i];
      if (!p.tok) continue;
      const cx = xForIndex(i, n, g);
      const bx = Math.round(cx - barW / 2);
      const totH = Math.max(2, (p.tok / maxTok) * volMaxH);
      const genH = p.tok > 0 ? totH * ((p.gtok || 0) / p.tok) : 0;
      const preH = totH - genH;
      const base = g.padT + g.plotH;
      if (genH > 0) {{
        ctx.fillStyle = "rgba(46, 230, 107, 0.34)";
        ctx.fillRect(bx, base - genH, barW, genH);
      }}
      if (preH > 0) {{
        ctx.fillStyle = "rgba(56, 189, 248, 0.38)";
        ctx.fillRect(bx, base - genH - preH, barW, preH);
      }}
    }}
    ctx.restore();
  }}

  // Primary Total Throughput area + crisp polyline
  if (UI.show.tps) {{
    const coords = pts.map((p, i) => ({{ x: xForIndex(i, n, g), y: yFor(p.tps), v: p.tps }}));
    if (coords.length >= 2) {{
      ctx.save();
      const grad = ctx.createLinearGradient(0, g.padT, 0, g.padT + g.plotH);
      grad.addColorStop(0, "rgba(46, 230, 107, 0.18)");
      grad.addColorStop(1, "rgba(46, 230, 107, 0.0)");
      ctx.beginPath();
      ctx.moveTo(coords[0].x, g.padT + g.plotH);
      for (const c of coords) ctx.lineTo(c.x, c.y);
      ctx.lineTo(coords[coords.length - 1].x, g.padT + g.plotH);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();

      ctx.beginPath();
      ctx.strokeStyle = "#2ee66b";
      ctx.lineWidth = 2.1;
      ctx.lineJoin = "miter";
      coords.forEach((c, idx) => idx === 0 ? ctx.moveTo(c.x, c.y) : ctx.lineTo(c.x, c.y));
      ctx.stroke();
      ctx.restore();
    }}
    if (coords.length <= 24) {{
      ctx.save();
      ctx.fillStyle = "#2ee66b";
      coords.forEach((c) => {{ ctx.beginPath(); ctx.arc(c.x, c.y, 2.5, 0, Math.PI * 2); ctx.fill(); }});
      ctx.restore();
    }}
    const lastC = coords[coords.length - 1];
    ctx.save();
    ctx.fillStyle = "#2ee66b";
    ctx.beginPath();
    ctx.arc(lastC.x, lastC.y, 3.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    drawRightTag(ctx, g.padL + g.plotW, lastC.y, lastC.v.toFixed(1), "#2ee66b", "#000", g.padR);
  }}

  // Secondary Decode Speed polyline
  if (UI.show.dtps) {{
    const coords = pts.map((p, i) => ({{ x: xForIndex(i, n, g), y: yFor(p.dtps), v: p.dtps }}));
    if (coords.length >= 2) {{
      ctx.save();
      ctx.beginPath();
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.6;
      ctx.lineJoin = "miter";
      coords.forEach((c, idx) => idx === 0 ? ctx.moveTo(c.x, c.y) : ctx.lineTo(c.x, c.y));
      ctx.stroke();
      ctx.restore();
    }}
    if (!UI.show.tps) {{
      const lastC = coords[coords.length - 1];
      drawRightTag(ctx, g.padL + g.plotW, lastC.y, lastC.v.toFixed(1), "#38bdf8", "#000", g.padR);
    }}
  }}

  // Synchronized crosshair
  if (UI.hoverIdx != null && UI.hoverIdx < n) {{
    const idx = UI.hoverIdx;
    const p = pts[idx];
    const cx = Math.round(xForIndex(idx, n, g)) + 0.5;
    const primaryVal = UI.show.tps ? p.tps : p.dtps;
    const cy = Math.round(yFor(primaryVal)) + 0.5;

    ctx.save();
    ctx.strokeStyle = "#7a7a7a";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(cx, g.padT);
    ctx.lineTo(cx, g.padT + g.plotH);
    ctx.stroke();

    if (UI.hoverPane === "tps") {{
      ctx.strokeStyle = "#555";
      ctx.beginPath();
      ctx.moveTo(g.padL, cy);
      ctx.lineTo(g.padL + g.plotW, cy);
      ctx.stroke();
    }}
    ctx.restore();

    if (UI.show.tps) {{
      ctx.save();
      ctx.fillStyle = "#000";
      ctx.strokeStyle = "#2ee66b";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, yFor(p.tps), 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }}
    if (UI.show.dtps) {{
      ctx.save();
      ctx.fillStyle = "#000";
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, yFor(p.dtps), 3.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }}
    drawXTimeTag(ctx, cx, g.padT + g.plotH, fmtClock(p.t), g.padL, g.padL + g.plotW);
    if (UI.hoverPane === "tps") {{
      drawRightTag(ctx, g.padL + g.plotW, cy, primaryVal.toFixed(1), "#eeeeee", "#000", g.padR);
    }}
  }}
}}

function drawUtilChart(pts) {{
  const L = t();
  const cv = $("cv_util");
  const {{ ctx, w, h }} = setupCanvas(cv);
  const g = chartGeometry(w, h);
  ctx.clearRect(0, 0, w, h);

  const gVals = pts.map((p) => p.gpu).filter(isNum);
  const cVals = pts.map((p) => p.cpu).filter(isNum);
  const avg = (arr) => arr.length ? `${{(arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(1)}}%` : "—";
  const maxV = (arr) => arr.length ? `${{Math.max(...arr).toFixed(1)}}%` : "—";
  let winDur = pts.reduce((a, p) => a + (p.dt > 0 ? p.dt : 0), 0);
  if (winDur <= 0 && pts.length >= 2) winDur = Math.max(0, pts[pts.length - 1].t - pts[0].t);
  $("util_win_summary").innerHTML = L.util_win_summary(fmtDur(winDur), avg(gVals), maxV(gVals), avg(cVals), maxV(cVals));
  $("util_thresh_summary").textContent = L.util_thresh_line(THRESH);

  const focusIdx = UI.hoverIdx != null && UI.hoverIdx < pts.length ? UI.hoverIdx : (pts.length ? pts.length - 1 : null);
  const fp = focusIdx != null ? pts[focusIdx] : null;
  const colFor = (v, rule, base) => {{
    const lv = levelOf(v, rule);
    return lv === "crit" ? "#ff3b3b" : (lv === "warn" ? "#f59e0b" : base);
  }};
  buildReadout($("util_readout"), fp ? [
    [L.rd_gpu, fmtUnit(fp.gpu, "%", 1), colFor(fp.gpu, THRESH.gpu_util, "#38bdf8")],
    [L.rd_cpu, fmtUnit(fp.cpu, "%", 1), colFor(fp.cpu, THRESH.cpu_util, "#c084fc")],
    [L.rd_vram, fmtUnit(fp.vram, "%", 1), colFor(fp.vram, THRESH.vram_pct, "#94a3b8")],
    [L.rd_temp, fmtUnit(fp.temp, "°C", 1), colFor(fp.temp, THRESH.gpu_temp, "#cccccc")],
  ] : [[L.rd_gpu, "—", "#888"]]);

  const yFor = (pct) => g.padT + g.plotH * (1 - Math.max(0, Math.min(100, pct)) / 100);

  // Subtle critical danger zone band [95%, 100%]
  if (UI.show.thresh) {{
    const yCrit = yFor(THRESH.gpu_util.crit);
    ctx.save();
    ctx.fillStyle = "rgba(255, 59, 59, 0.08)";
    ctx.fillRect(g.padL, g.padT, g.plotW, Math.max(0, yCrit - g.padT));
    ctx.restore();
  }}

  drawGridAndXAxis(ctx, pts, g, w, h);

  // Fixed 0..100% grid
  ctx.save();
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  for (const tv of [0, 25, 50, 75, 100]) {{
    const y = Math.round(yFor(tv)) + 0.5;
    ctx.strokeStyle = "#1b1b1b";
    ctx.beginPath();
    ctx.moveTo(g.padL, y);
    ctx.lineTo(g.padL + g.plotW, y);
    ctx.stroke();
    ctx.fillStyle = "#7a7a7a";
    ctx.fillText(`${{tv}}%`, g.padL + g.plotW + 6, y);
  }}
  ctx.restore();

  // Threshold dashed reference lines (labels anchored cleanly on left edge with dark pill backdrop)
  if (UI.show.thresh) {{
    const drawRef = (val, color, label) => {{
      const y = Math.round(yFor(val)) + 0.5;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(g.padL, y);
      ctx.lineTo(g.padL + g.plotW, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
      const tw = Math.ceil(ctx.measureText(label).width) + 8;
      const lx = g.padL + 4;
      const ly = Math.max(g.padT + 1, y - 13);
      ctx.fillStyle = "rgba(5, 5, 5, 0.85)";
      ctx.fillRect(lx, ly, tw, 12);
      ctx.fillStyle = color;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(label, lx + 4, ly + 6.5);
      ctx.restore();
    }};
    drawRef(THRESH.gpu_util.warn, "rgba(245, 158, 11, 0.78)", L.warn_axis);
    drawRef(THRESH.gpu_util.crit, "rgba(255, 59, 59, 0.92)", L.crit_axis);
  }}

  if (!pts.length) {{
    ctx.fillStyle = "#555";
    ctx.textAlign = "center";
    ctx.fillText(L.collecting, g.padL + g.plotW / 2, g.padT + g.plotH / 2);
    return;
  }}

  const n = pts.length;
  const mapSeries = (key) => pts.map((p, i) => isNum(p[key]) ? {{ x: xForIndex(i, n, g), y: yFor(p[key]), v: p[key] }} : null);

  const gpuCoords = UI.show.gpu ? mapSeries("gpu") : [];
  const cpuCoords = UI.show.cpu ? mapSeries("cpu") : [];
  const vramCoords = UI.show.vram ? mapSeries("vram") : [];

  // Subtle GPU area wash so the polyline silhouette pops
  if (UI.show.gpu) {{
    const valid = gpuCoords.filter(Boolean);
    if (valid.length >= 2) {{
      ctx.save();
      const grad = ctx.createLinearGradient(0, g.padT, 0, g.padT + g.plotH);
      grad.addColorStop(0, "rgba(56, 189, 248, 0.14)");
      grad.addColorStop(1, "rgba(56, 189, 248, 0.0)");
      ctx.beginPath();
      ctx.moveTo(valid[0].x, g.padT + g.plotH);
      valid.forEach((c) => ctx.lineTo(c.x, c.y));
      ctx.lineTo(valid[valid.length - 1].x, g.padT + g.plotH);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.restore();
    }}
  }}

  if (UI.show.vram) {{
    drawSegmentedThresholdLine(ctx, vramCoords, "#94a3b8", THRESH.vram_pct.warn, THRESH.vram_pct.crit, true);
  }}
  if (UI.show.cpu) {{
    drawSegmentedThresholdLine(ctx, cpuCoords, "#c084fc", THRESH.cpu_util.warn, THRESH.cpu_util.crit, false);
  }}
  if (UI.show.gpu) {{
    drawSegmentedThresholdLine(ctx, gpuCoords, "#38bdf8", THRESH.gpu_util.warn, THRESH.gpu_util.crit, false);
  }}

  // Sparse-point dots + right-axis live ticker tags (deconflicted vertically)
  const rightTags = [];
  const addTip = (coords, rule, base) => {{
    const valid = coords.filter(Boolean);
    if (!valid.length) return;
    if (valid.length <= 24) {{
      ctx.save();
      valid.forEach((c) => {{
        ctx.fillStyle = colFor(c.v, rule, base);
        ctx.beginPath();
        ctx.arc(c.x, c.y, 2.3, 0, Math.PI * 2);
        ctx.fill();
      }});
      ctx.restore();
    }}
    const last = valid[valid.length - 1];
    const col = colFor(last.v, rule, base);
    ctx.save();
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(last.x, last.y, 3.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    rightTags.push({{ y: last.y, text: `${{last.v.toFixed(0)}}%`, bg: col, fg: col === "#ff3b3b" ? "#fff" : "#000" }});
  }};
  if (UI.show.gpu) addTip(gpuCoords, THRESH.gpu_util, "#38bdf8");
  if (UI.show.cpu) addTip(cpuCoords, THRESH.cpu_util, "#c084fc");
  rightTags.sort((a, b) => a.y - b.y);
  for (let i = 1; i < rightTags.length; i++) {{
    if (rightTags[i].y - rightTags[i - 1].y < 18) {{
      rightTags[i].y = Math.min(g.padT + g.plotH - 8, rightTags[i - 1].y + 18);
    }}
  }}
  rightTags.forEach((tg) => drawRightTag(ctx, g.padL + g.plotW, tg.y, tg.text, tg.bg, tg.fg, g.padR));

  // Synchronized crosshair
  if (UI.hoverIdx != null && UI.hoverIdx < n) {{
    const idx = UI.hoverIdx;
    const p = pts[idx];
    const cx = Math.round(xForIndex(idx, n, g)) + 0.5;
    const primaryV = (UI.show.gpu && isNum(p.gpu)) ? p.gpu : (isNum(p.cpu) ? p.cpu : null);

    ctx.save();
    ctx.strokeStyle = "#7a7a7a";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(cx, g.padT);
    ctx.lineTo(cx, g.padT + g.plotH);
    ctx.stroke();

    if (UI.hoverPane === "util" && primaryV != null) {{
      const cy = Math.round(yFor(primaryV)) + 0.5;
      ctx.strokeStyle = "#555";
      ctx.beginPath();
      ctx.moveTo(g.padL, cy);
      ctx.lineTo(g.padL + g.plotW, cy);
      ctx.stroke();
    }}
    ctx.restore();

    const ring = (v, rule, base) => {{
      if (!isNum(v)) return;
      ctx.save();
      ctx.fillStyle = "#000";
      ctx.strokeStyle = colFor(v, rule, base);
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, yFor(v), 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }};
    if (UI.show.gpu) ring(p.gpu, THRESH.gpu_util, "#38bdf8");
    if (UI.show.cpu) ring(p.cpu, THRESH.cpu_util, "#c084fc");
    if (UI.show.vram) ring(p.vram, THRESH.vram_pct, "#94a3b8");

    drawXTimeTag(ctx, cx, g.padT + g.plotH, fmtClock(p.t), g.padL, g.padL + g.plotW);
    if (UI.hoverPane === "util" && primaryV != null) {{
      drawRightTag(ctx, g.padL + g.plotW, yFor(primaryV), `${{primaryV.toFixed(1)}}%`, "#eeeeee", "#000", g.padR);
    }}
  }}
}}

function positionTooltip(tt, wrap, cx) {{
  const rw = wrap.clientWidth;
  const tw = tt.offsetWidth || 240;
  const left = (cx + 16 + tw <= rw - 66) ? (cx + 16) : Math.max(8, cx - tw - 16);
  tt.style.left = `${{Math.round(left)}}px`;
  tt.style.top = "10px";
}}

function renderTooltip(pane, idx) {{
  const ttTps = $("tt_tps");
  const ttUtil = $("tt_util");
  const pts = UI.slicePts;
  if (idx == null || !pts.length || idx < 0 || idx >= pts.length) {{
    ttTps.classList.remove("show");
    ttUtil.classList.remove("show");
    return;
  }}
  const L = t();
  const p = pts[idx];
  const n = pts.length;
  const offsetSec = Math.max(0, p.t - pts[0].t);

  const fillTT = (el, headL, headR, rows) => {{
    el.replaceChildren();
    const hd = document.createElement("div");
    hd.className = "tt-head";
    const s1 = document.createElement("span");
    s1.textContent = headL;
    const s2 = document.createElement("span");
    s2.className = "tt-sub";
    s2.textContent = headR;
    hd.appendChild(s1);
    hd.appendChild(s2);
    el.appendChild(hd);
    rows.forEach(([k, v, col]) => {{
      const r = document.createElement("div");
      r.className = "tt-row";
      const dk = document.createElement("span");
      dk.className = "tt-k";
      dk.textContent = k;
      const dv = document.createElement("span");
      dv.className = "tt-v";
      dv.textContent = v;
      if (col) dv.style.color = col;
      r.appendChild(dk);
      r.appendChild(dv);
      el.appendChild(r);
    }});
    el.classList.add("show");
  }};

  const wrap = pane === "tps" ? $("wrap_tps") : $("wrap_util");
  const g = chartGeometry(wrap.clientWidth, wrap.clientHeight);
  const cx = xForIndex(idx, n, g);

  if (pane === "tps") {{
    ttUtil.classList.remove("show");
    let cumTok = 0;
    let cumDur = 0;
    for (let i = 0; i <= idx; i++) {{
      cumTok += pts[i].tok || 0;
      cumDur += pts[i].active_dt || 0;
    }}
    const cumAvg = cumDur > 0 ? (cumTok / cumDur) : 0;
    fillTT(ttTps, fmtClock(p.t), L.tt_offset(fmtDur(offsetSec)), [
      [L.tt_total_tps, `${{p.tps.toFixed(1)}} tok/s`, "#2ee66b"],
      [L.tt_decode_tps, `${{p.dtps.toFixed(1)}} tok/s`, "#38bdf8"],
      [L.tt_slice_tok((p.dt || 0).toFixed(1)), `+${{fmtTok(p.tok)}} tok`, "#eee"],
      [L.tt_slice_split, `+${{fmtTok(p.gtok)}} / +${{fmtTok(p.ptok)}}`, "#aaa"],
      [L.tt_win_cum(fmtDur(cumDur)), `${{fmtTok(cumTok)}} tok`, "#eee"],
      [L.tt_win_avg, `${{cumAvg.toFixed(1)}} tok/s`, "#ccc"],
      [L.tt_sess_cum, `${{fmtTok(p.c_tok)}} tok`, "#aaa"],
      [L.tt_active, String(p.act ?? 0), p.act > 0 ? "#38bdf8" : "#888"],
    ]);
    positionTooltip(ttTps, wrap, cx);
  }} else {{
    ttTps.classList.remove("show");
    const tagVal = (v, unit, rule, base) => {{
      if (!isNum(v)) return ["—", "#888"];
      const lv = levelOf(v, rule);
      const suffix = lv === "crit" ? ` [${{L.tag_full}}]` : (lv === "warn" ? ` [${{L.tag_warn}}]` : "");
      const col = lv === "crit" ? "#ff3b3b" : (lv === "warn" ? "#f59e0b" : base);
      return [`${{v.toFixed(1)}}${{unit}}${{suffix}}`, col];
    }};
    const [gv, gc] = tagVal(p.gpu, "%", THRESH.gpu_util, "#38bdf8");
    const [cv, cc] = tagVal(p.cpu, "%", THRESH.cpu_util, "#c084fc");
    const [vv, vc] = tagVal(p.vram, "%", THRESH.vram_pct, "#94a3b8");
    const [rv, rc] = tagVal(p.ram, "%", THRESH.ram_pct, "#ccc");
    const [tv, tc] = tagVal(p.temp, " °C", THRESH.gpu_temp, "#ccc");
    fillTT(ttUtil, fmtClock(p.t), L.tt_offset(fmtDur(offsetSec)), [
      [L.tt_gpu, gv, gc],
      [L.tt_cpu, cv, cc],
      [L.tt_vram, vv, vc],
      [L.tt_ram, rv, rc],
      [L.tt_temp, tv, tc],
    ]);
    positionTooltip(ttUtil, wrap, cx);
  }}
}}

function renderCharts(d) {{
  const allPts = Array.isArray(d.history) ? d.history : [];
  UI.slicePts = filterWindow(allPts);
  if (UI.hoverIdx != null && UI.hoverIdx >= UI.slicePts.length) {{
    UI.hoverIdx = UI.slicePts.length ? UI.slicePts.length - 1 : null;
  }}
  drawThroughputChart(UI.slicePts, d);
  drawUtilChart(UI.slicePts);
  if (UI.hoverIdx != null && UI.hoverPane) {{
    renderTooltip(UI.hoverPane, UI.hoverIdx);
  }}
}}

function renderAll(d) {{
  UI.lastData = d;
  if (d.thresholds) THRESH = d.thresholds;
  renderCards(d);
  renderCharts(d);
}}

function bindChartHover(wrapId, pane) {{
  const wrap = $(wrapId);
  const onPoint = (clientX) => {{
    const pts = UI.slicePts;
    if (!pts.length) return;
    const rect = wrap.getBoundingClientRect();
    const g = chartGeometry(rect.width, rect.height);
    const relX = clientX - rect.left - g.padL;
    const frac = Math.max(0, Math.min(1, relX / g.plotW));
    const idx = pts.length === 1 ? 0 : Math.round(frac * (pts.length - 1));
    UI.hoverIdx = idx;
    UI.hoverPane = pane;
    if (UI.lastData) {{
      drawThroughputChart(pts, UI.lastData);
      drawUtilChart(pts);
      renderTooltip(pane, idx);
    }}
  }};
  wrap.addEventListener("mousemove", (e) => onPoint(e.clientX));
  wrap.addEventListener("touchmove", (e) => {{
    if (e.touches && e.touches[0]) onPoint(e.touches[0].clientX);
  }}, {{ passive: true }});
  wrap.addEventListener("mouseleave", () => {{
    UI.hoverIdx = null;
    UI.hoverPane = null;
    renderTooltip(null, null);
    if (UI.lastData) renderCharts(UI.lastData);
  }});
}}

bindChartHover("wrap_tps", "tps");
bindChartHover("wrap_util", "util");

$("lang_seg").addEventListener("click", (e) => {{
  const btn = e.target.closest("button[data-lang]");
  if (!btn) return;
  UI.lang = btn.dataset.lang;
  try {{ localStorage.setItem("qwen4_mon_lang", UI.lang); }} catch (_e) {{}}
  applyI18n();
}});
$("win_seg").addEventListener("click", (e) => {{
  const btn = e.target.closest("button[data-win]");
  if (!btn) return;
  UI.windowSec = Number(btn.dataset.win);
  UI.hoverIdx = null;
  renderTooltip(null, null);
  applyI18n();
}});
$("scale_seg").addEventListener("click", (e) => {{
  const btn = e.target.closest("button[data-scale]");
  if (!btn) return;
  UI.tpsScale = btn.dataset.scale;
  applyI18n();
}});
document.querySelectorAll(".leg-btn").forEach((btn) => {{
  btn.addEventListener("click", () => {{
    const key = btn.dataset.series;
    UI.show[key] = !UI.show[key];
    btn.classList.toggle("off", !UI.show[key]);
    if (UI.lastData) renderCharts(UI.lastData);
  }});
}});
window.addEventListener("resize", () => {{
  if (UI.lastData) renderCharts(UI.lastData);
}});

async function refresh() {{
  try {{
    const d = await fetch(DATA_PATH, {{ cache: "no-store" }}).then((r) => r.json());
    renderAll(d);
  }} catch (_e) {{
    $("stamp").textContent = t().unavailable;
  }}
}}

applyI18n();
refresh();
setInterval(refresh, POLL_MS);
</script></body></html>"""
