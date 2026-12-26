"""Create Windows desktop shortcuts for the local service."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .environment import SetupError

_WRAPPER_SOURCE = r'''
using System;
using System.Diagnostics;
using System.IO;
public static class MoETurboShortcut {
  public static int Main(string[] args) {
    if (args.Length != 2) return 2;
    var root = Path.GetFullPath(args[0]);
    var command = args[1];
    var psi = new ProcessStartInfo {
      FileName = Environment.GetEnvironmentVariable("ComSpec") ?? "cmd.exe",
      Arguments = "/d /c \"\"" + Path.Combine(root, "MoE-Turbo.cmd") + "\" " + command + "\"",
      WorkingDirectory = root,
      UseShellExecute = false,
      CreateNoWindow = false
    };
    using (var process = Process.Start(psi)) {
      if (process == null) return 3;
      process.WaitForExit();
      return process.ExitCode;
    }
  }
}
'''


def create_desktop_shortcuts(root: Path, desktop: Path | None = None) -> tuple[Path, Path]:
    """Create executable wrappers and Start/Stop .lnk files on the Windows desktop."""

    if os.name != "nt":
        raise SetupError("桌面快捷方式只支持 Windows。")
    root = root.resolve()
    command_file = root / "MoE-Turbo.cmd"
    if not command_file.is_file():
        raise SetupError(f"缺少入口文件：{command_file}")
    powershell = shutil.which("powershell.exe")
    if not powershell:
        raise SetupError("未找到 Windows PowerShell，无法创建桌面快捷方式。")
    desktop = (desktop or Path(os.environ.get("USERPROFILE", "")) / "Desktop").resolve()
    if not desktop.is_dir():
        raise SetupError(f"桌面目录不存在：{desktop}")

    wrapper_dir = root / ".runtime" / "desktop-shortcuts"
    wrapper_dir.mkdir(parents=True, exist_ok=True)
    script = r'''
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath($env:MOE_TURBO_ROOT)
$desktop = [IO.Path]::GetFullPath($env:MOE_TURBO_DESKTOP)
$wrapper = [IO.Path]::GetFullPath($env:MOE_TURBO_WRAPPER)
$source = $env:MOE_TURBO_WRAPPER_SOURCE
foreach ($name in @('MoE-Turbo.Start.exe', 'MoE-Turbo.Stop.exe')) {
  $path = Join-Path $wrapper $name
  if (!(Test-Path -LiteralPath $path)) {
    Add-Type -TypeDefinition $source -OutputAssembly $path -OutputType ConsoleApplication -Language CSharp
  }
}
$wsh = New-Object -ComObject WScript.Shell
$items = @(
  @{ Name = 'MoE-Turbo - 启动服务.lnk'; Target = (Join-Path $wrapper 'MoE-Turbo.Start.exe'); Command = 'start' },
  @{ Name = 'MoE-Turbo - 关闭服务.lnk'; Target = (Join-Path $wrapper 'MoE-Turbo.Stop.exe'); Command = 'stop' }
)
foreach ($item in $items) {
  $link = $wsh.CreateShortcut((Join-Path $desktop $item.Name))
  $link.TargetPath = $item.Target
  $link.Arguments = ('"' + $root + '" ' + $item.Command)
  $link.WorkingDirectory = $root
  $link.Description = 'MoE-Turbo Windows local inference service'
  $link.Save()
}
'''
    env = dict(os.environ)
    env.update(
        MOE_TURBO_ROOT=str(root),
        MOE_TURBO_DESKTOP=str(desktop),
        MOE_TURBO_WRAPPER=str(wrapper_dir),
        MOE_TURBO_WRAPPER_SOURCE=_WRAPPER_SOURCE,
    )
    subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", script],
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return (
        desktop / "MoE-Turbo - 启动服务.lnk",
        desktop / "MoE-Turbo - 关闭服务.lnk",
    )
