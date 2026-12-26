"""Build missing local calibration executables independently of the inference engine."""

from pathlib import Path
from tempfile import TemporaryDirectory

from . import engines, environment


def _command(*args) -> str:
    return " ".join('"' + str(arg).replace("%", "%%").replace('"', '""') + '"' for arg in args)


def ensure_calibration_tools(root: Path, env: dict[str, str], *programs: Path) -> None:
    missing = [exe for exe in programs if not engines.has_program(exe)]
    if not missing:
        return
    tools = engines.toolchain_state(root, env, require_cuda=False)
    if not tools.nvcc:
        missing = [exe for exe in missing if exe.stem != "machine_transfer"]
    if not missing:
        return
    if not tools.ready:
        raise environment.SetupError("硬件校准缺少 " + "、".join(tools.problems))
    targets = [exe.stem for exe in missing]
    cuda = "machine_transfer" in targets
    with TemporaryDirectory(prefix="calibration-", dir=root / ".work/tmp") as stage:
        build = Path(stage)
        configure = [
            tools.cmake,
            "-S",
            root,
            "-B",
            build,
            "-G",
            "Ninja",
            f"-DCMAKE_MAKE_PROGRAM={tools.ninja}",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_TESTING=OFF",
            "-DMOE_ENABLE_CUDA_TRANSFER=" + ("ON" if cuda else "OFF"),
        ]
        if cuda:
            arch = environment.get_env(env, "MOE_CUDA_ARCH") or "native"
            configure.extend(
                [f"-DCMAKE_CUDA_COMPILER={tools.nvcc}", f"-DCMAKE_CUDA_ARCHITECTURES={arch}"]
            )
        script = build / "build.cmd"
        lines = engines.compiler_prelude(tools.local_msvc or tools.vcvars, tools.nvcc)
        lines.extend(
            [
                _command(*configure),
                "if errorlevel 1 exit /b 1",
                _command(tools.cmake, "--build", build, "--parallel", 2, "--target", *targets),
                "exit /b %ERRORLEVEL%",
            ]
        )
        script.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
        command = environment.get_env(env, "COMSPEC") or "cmd.exe"
        code, out, error = environment.capture(
            [command, "/d", "/c", str(script)], cwd=root, env=env, timeout=300
        )
        if code or any(not engines.has_program(build / exe.name) for exe in missing):
            raise environment.SetupError(
                "校准程序构建失败 " + (error or out or ", ".join(targets))[-500:]
            )
        for exe in missing:
            exe.parent.mkdir(parents=True, exist_ok=True)
            (build / exe.name).replace(exe)
