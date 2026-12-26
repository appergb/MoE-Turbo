"""Single composition root for the provider, offline measurements and maintenance."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
from sys import platform
from typing import TYPE_CHECKING

from inference.execute.polystrata import EngineFiles, PolyStrata, upstream
from inference.placement.features import diagnostic_experiment
from inference.placement.plan import Plan
from models.qwen4_35b_a3b.assets import group_assets

if TYPE_CHECKING:
    from models.qwen4_35b_a3b.codec import Qwen4Codec


class Application:
    def __init__(self, root: Path, executable: Path | None = None):
        self.root = root.resolve()
        self.model = self.root / ".runtime" / "model"
        native = self.root / "build" / "native" / "strata-poly.exe"
        stock = self.root / "build" / "upstream" / "strata-poly.exe"
        self.exe = (executable or (native if native.is_file() else stock)).resolve()
        self.source = self.root / ".work" / "upstream" / "polystrata"
        self.reports = self.root / "reports"
        self.reports.mkdir(parents=True, exist_ok=True)

    def codec(self) -> Qwen4Codec:
        from models.qwen4_35b_a3b.codec import Qwen4Codec

        return Qwen4Codec(self.model)

    def measurement(self):
        return self._idle_measurement() if platform == "win32" else nullcontext()

    @contextmanager
    def _idle_measurement(self):
        from windows.machine.power import execution_state, measurement
        from windows.maintenance.operator import service_lock

        (self.root / ".runtime").mkdir(parents=True, exist_ok=True)
        with service_lock(self.root), measurement(execution_state()):
            yield

    def assess_speed(self, path: Path) -> int:
        from verification.acceptance.adapters import JsonlReportReader, TextJsonPresenter
        from verification.acceptance.target import evaluate_speed

        result = evaluate_speed(path, JsonlReportReader())
        target = path.with_suffix(".speed.json")
        with target.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        print(TextJsonPresenter().render_summary(result))
        if not result["speed_target"]["matches_gpu_platform"]:
            print("当前为本机对照，RTX 4070 Laptop 8 GB 的验收需在指定平台上完成。")
        print(f"已保存速度验收记录 {target}。模型质量需独立核对。")
        return result["exit_code"]

    def rebuild_native(self) -> Path:
        import os

        from upstream.prepare import overlay
        from windows.setup.engines import build_native_engine
        from windows.setup.environment import prepare_work_dirs
        from windows.setup.rebuild import rebuild

        prepare_work_dirs(self.root)
        with self._idle_measurement():
            env = dict(os.environ)
            destination = rebuild(
                self.root,
                self.source,
                stage=overlay,
                compile_engine=lambda: build_native_engine(self.root, env, rebuild=True),
                require_logits=env.get("MOE_LOGITS", "").upper() == "ON",
            )

        self.calibrate_if_needed()
        return destination

    @property
    def native_storage(self) -> bool:
        from windows.setup.engines import has_program

        return self.exe == self.root / "build/native/strata-poly.exe" and has_program(self.exe)

    def formats(self, codec: Qwen4Codec):
        from serving.generation.constraints import Formats

        return Formats(upstream(self.source), codec.special)

    def verify(self, *groups: str, force: bool = False) -> None:
        stamp = self.root / ".runtime" / "verified.json"
        known = json.loads(stamp.read_text("utf-8")) if stamp.is_file() else {}
        for group in groups:
            for asset in group_assets(group):
                path = asset.path(self.model)
                key = f"{group}/{asset.sha256}"
                stat = path.stat()
                metadata = [
                    stat.st_dev,
                    stat.st_ino,
                    stat.st_size,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                ]
                if force or known.get(key, known.get(asset.sha256)) != metadata:
                    asset.check(path)
                known[key] = metadata
        stamp.write_text(json.dumps(known), encoding="utf-8")

    def llama_directory(self, plan: Plan) -> Path:
        name = "llama" if plan.backend == "llama-cuda" else plan.backend
        return self.root / "build" / name

    def asset_digests(self, plan: Plan) -> dict:
        hashes = {
            name: {a.name: a.sha256 for a in group_assets(name)}
            for name in (*plan.assets, "encoder")
        }
        result = {"asset_hashes": hashes}
        for key, name in zip(("weights_sha256", "draft_sha256"), plan.assets, strict=False):
            result[key] = hashlib.sha256(
                json.dumps(hashes[name], sort_keys=True).encode()
            ).hexdigest()
        return result

    def instrumentation(self, plan: Plan) -> str | None:
        if plan.trace_experts:
            return "expert-trace"
        if plan.trace_steps:
            return "step-trace"
        diagnostic = diagnostic_experiment(
            plan.experiments,
            expert_half_life=plan.expert_half_life,
            trades_per_round=plan.trades_per_round,
        )
        if diagnostic:
            return diagnostic
        if plan.backend == "poly" and self.exe.parent.name.lower() in ("probe", "profile"):
            return self.exe.parent.name.lower()
        return None

    def executable_digest(self, plan: Plan | None = None) -> str:
        path = (
            self.exe
            if not plan or plan.backend == "poly"
            else self.llama_directory(plan) / "llama.dll"
        )
        with path.open("rb") as src:
            return hashlib.file_digest(src, "sha256").hexdigest()

    def child_environment(self) -> dict[str, str]:
        from windows.setup.environment import localized_environment

        (self.root / ".work/tmp").mkdir(parents=True, exist_ok=True)
        return localized_environment(self.root)

    def executor(self, plan: Plan, label: str):
        files = self.native_files(plan, label) if plan.backend == "poly" else None
        self.verify(*plan.assets)
        if files is None:
            import tomllib

            from inference.execute.llama.runner import Llama

            lock = tomllib.loads((self.root / "upstream/llama.toml").read_text("utf-8"))
            return Llama(
                self.llama_directory(plan),
                lock["dll_sha256"],
                group_assets(plan.weights)[0].path(self.model),
                plan,
            )
        return PolyStrata(upstream(self.source), files, plan, env=self.child_environment())

    def native_files(self, plan: Plan, label: str) -> EngineFiles:
        if not label or not all(c.isalnum() or c in "_-" for c in label):
            raise ValueError("Invalid engine label")
        if self.exe.is_file() and self.exe.stat().st_size == 0:
            raise ValueError(f"Engine executable is empty: {self.exe}")
        if self.exe == self.root / "build/upstream/strata-poly.exe":
            from inference.placement.settings import require_stock_compatible

            require_stock_compatible(plan)
        proposal_ids = None
        if plan.draft_vocabulary == "dynamic":
            asset = next(a for a in group_assets("encoder") if a.name == "tiktoken.model")
            proposal_ids = asset.path(self.model)
            asset.check(proposal_ids)
        elif plan.draft_vocabulary != "full":
            import tomllib

            lock = tomllib.loads((self.root / "upstream/polystrata.toml").read_text("utf-8"))
            spec = lock["draft_vocabulary"][plan.draft_vocabulary]
            proposal_ids = self.source / "terminal" / "data" / spec["file"]
            if hashlib.sha256(proposal_ids.read_bytes()).hexdigest() != spec["sha256"]:
                raise ValueError("Modified proposal vocabulary")
        return EngineFiles(
            self.exe,
            group_assets(plan.weights)[0].path(self.model),
            group_assets(plan.drafter)[0].path(self.model) if plan.draft == "dflash2" else None,
            self.root,
            self.root / ".work" / "logs" / (label + ".log"),
            proposal_ids,
        )

    def machine(self):
        from windows.machine.measure import calibrated
        from windows.machine.probe import probe

        return calibrated(self.root, probe())

    def calibrate_if_needed(self, host=None, *, log=print) -> None:
        import subprocess

        try:
            report = self.calibrate(host=host, missing_only=True)
        except (
            OSError,
            RuntimeError,
            ValueError,
            OverflowError,
            subprocess.SubprocessError,
        ) as exc:
            log(f"跳过本次硬件校准，保留已有配置。{exc}")
            return
        if "transfer_unavailable" in report:
            log(f"显卡传输校准不可用。{report['transfer_unavailable']}")
        elif report:
            log("本机硬件校准已完成。")

    def calibrate(self, *, host=None, missing_only=False):
        with self._idle_measurement():
            return self._calibrate(host or self.machine(), missing_only)

    def _calibrate(self, host, missing_only: bool):
        from windows.machine import measure, transfer
        from windows.setup.calibration import ensure_calibration_tools

        cpu = measure.cached_bandwidth(self.root, host) if missing_only else None
        cache = transfer.default_cache_path(self.root)
        need_gpu = bool(host.architecture) and (
            not missing_only or transfer.load_cached_calibration(cache, host) is None
        )
        programs = [] if cpu else [measure.bandwidth_exe(self.root)]
        if need_gpu:
            programs.append(transfer.default_transfer_exe(self.root))
        if not programs:
            return {}
        ensure_calibration_tools(self.root, self.child_environment(), *programs)
        report = cpu or measure.calibrate(self.root, host, persist=False)
        details = {}
        if need_gpu:
            device = transfer.ExecutableTransferCalibrator(transfer.default_transfer_exe(self.root))
            try:
                raw, result = device.run_raw()
            except transfer.TransferUnavailableError as exc:
                details["transfer_unavailable"] = str(exc)
            else:
                if not transfer.matches_machine(result, host):
                    raise RuntimeError("Transfer calibration did not match the selected adapter")
                details["transfer"] = measure.transfer_summary(result)
                transfer.save_calibration_json(cache, raw)
        if cpu is None:
            measure.save_bandwidth(self.root, report)
        return {**report, **details}

    def recommended(
        self,
        context: int = 32768,
        concurrency: int = 1,
        backend: str | None = None,
        *,
        laptop_text: bool = False,
    ) -> Plan:
        from inference.placement.plan import recommend

        return recommend(
            self.machine(),
            context,
            concurrency,
            backend,
            native_storage=self.native_storage,
            laptop_text=laptop_text,
        )

    def boundary_sensors(self, host):
        from windows.machine.observe import WindowsSensors

        return WindowsSensors(host, self.root, interval=5.0, history=60)

    def installed_plan(self, overrides: dict) -> Plan:
        from inference.placement.settings import checked, configure

        path = self.root / ".runtime" / "plan.json"
        installed = checked(json.loads(path.read_text("utf-8-sig"))) if path.is_file() else {}
        settings = {**installed, **checked(overrides)}
        plan = self.recommended(
            context=settings.get("context", 32768),
            concurrency=settings.get("concurrency", 1),
            backend=settings.get("backend"),
        )
        return configure(plan, installed, overrides)

    def local(self, plan: Plan, label: str = "native"):
        engine = self.executor(plan, label)
        try:
            local, formats, _ = self._runtime(engine, plan)
            return local, formats
        except BaseException:
            engine.close()
            raise

    def vision(self, plan: Plan):
        from inference.vision.reader import Reader
        from inference.vision.video import Video
        from windows.setup.vision.selection import select_reader

        reader = select_reader(self.root, plan.backend, self.exe)
        if reader is None:
            raise RuntimeError("缺少支持图片和视频的视觉程序，请运行 MoE-Turbo.cmd setup")
        self.verify("vision")
        return Reader(
            upstream(self.source),
            self.root / ".work" / "tmp",
            {
                "exe": str(reader),
                "model": str(group_assets(plan.weights)[0].path(self.model)),
                "mmproj": str(group_assets("vision")[0].path(self.model)),
                "gpu": False,
                "threads": min(12, plan.threads or 12),
            },
            env=self.child_environment(),
            video=Video(
                json.loads(
                    (self.model / "encoder/video_preprocessor_config.json").read_text("utf-8")
                )
            ),
        )

    def _runtime(self, executor, plan: Plan | None, media=None):
        from importlib import import_module

        from models.qwen4_35b_a3b.assets import MODEL_ID
        from models.qwen4_35b_a3b.codec import Qwen4Codec
        from monitoring.health.meters import Meters
        from serving.generation.constraints import Formats, ToolArguments
        from serving.generation.turn import LocalModel

        wire = upstream(self.source)
        arguments = ToolArguments(import_module("serve.frontend").parse_tool_call)
        codec = Qwen4Codec(self.model, arguments)
        if media is None:
            if plan is None:
                raise ValueError("The model plan is required to select a vision reader")
            media = self.vision(plan)
        try:
            meters = Meters(trace=getattr(executor, "trace", None))
            local = LocalModel(MODEL_ID, codec, executor, media, meters)
            return local, Formats(wire, codec.special), wire
        except BaseException:
            media.close()
            raise

    def bind(self, executor, accounts: dict[str, str], *, media=None, plan: Plan | None = None):
        from serving.anthropic import api as anthropic
        from serving.anthropic.messages import Messages
        from serving.gemini import api as gemini
        from serving.gemini.content import Content
        from serving.gemini.interactions import Interactions
        from serving.openai import api as openai
        from serving.openai.chat import Chat
        from serving.openai.responses import Responses
        from serving.resources.store import Resources
        from serving.transport.http import Accounts, Endpoint
        from serving.transport.operation import ToolOrders

        local, formats, wire = self._runtime(executor, plan, media)
        resources = Resources()
        auth = Accounts(accounts)
        deps = (local, formats, resources, wire, ToolOrders())
        content = Content(*deps)
        apps = {
            "openai": openai.mount(Endpoint("openai", auth), Chat(*deps), Responses(*deps)),
            "anthropic": anthropic.mount(Endpoint("anthropic", auth), Messages(*deps)),
            "gemini": gemini.mount(
                Endpoint("gemini", auth), content, Interactions(*deps, resolve=content.file)
            ),
        }
        return local, apps

    def serve(self, args, host, plan):
        import asyncio
        import time
        from contextlib import ExitStack, closing

        from monitoring.console.api import mount
        from verification.workloads.run import prompt, timed
        from windows.launch.serve import Address, credentials, until_signal
        from windows.machine.observe import WindowsSensors
        from windows.maintenance.operator import Operator, service_lock

        accounts = credentials(self.root / ".runtime" / "accounts.json")
        with ExitStack() as resources:
            resources.enter_context(service_lock(self.root))
            started = time.monotonic()
            engine = resources.enter_context(closing(self.executor(plan, "service")))
            local, apps = self.bind(engine, accounts, plan=plan)
            resources.callback(local.media.close)
            local.measurements.timings(load_s=time.monotonic() - started)
            sensors = resources.enter_context(closing(WindowsSensors(host, self.root)))
            addresses = [Address(name, args.host, getattr(args, name + "_port")) for name in apps]
            apps["monitor"] = mount(
                local.id,
                {
                    "draft": plan.draft,
                    "context": plan.context,
                    "concurrency": plan.concurrency,
                    "kv": plan.kv,
                },
                local.measurements,
                sensors,
                self.root / "upstream/chartjs/chart.umd.min.js",
                networks=[
                    "127.0.0.0/8",
                    "::1/128",
                    *(args.monitor_network or ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"]),
                ],
            )
            addresses.append(Address("monitor", args.monitor_host, args.monitor_port))

            def measure():
                ids = prompt(local.codec, "code", min(2048, plan.context // 2), 1, "off")
                stats, _ = timed(
                    engine, ids, min(256, plan.context - len(ids)), {"temperature": 0, "seed": 42}
                )
                return stats

            operator = Operator(self.root, local, engine.restart, measure)
            asyncio.run(until_signal(apps, addresses, operator))
