@echo off
setlocal EnableExtensions
chcp 65001 >nul
title MoE-Turbo

set "CMD=%~1"
if /i "%CMD%"=="help" goto usage
if /i "%CMD%"=="--help" goto usage
if /i "%CMD%"=="-h" goto usage
if /i "%CMD%"=="/?" goto usage

set "SHOW_PAUSE="
if "%CMD%"=="" set "SHOW_PAUSE=1"

cd /d "%~dp0" || goto cd_fail
set "ROOT=%CD%"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME="
set "PYTHONPATH="

if not exist "%ROOT%\.work\tmp" mkdir "%ROOT%\.work\tmp" >nul 2>&1
set "TMP=%ROOT%\.work\tmp"
set "TEMP=%ROOT%\.work\tmp"
set "TMPDIR=%TEMP%"
set "UV_CACHE_DIR=%ROOT%\.work\cache\uv"
set "UV_PYTHON_INSTALL_DIR=%ROOT%\.work\python"
set "UV_PROJECT_ENVIRONMENT=%ROOT%\.venv"
set "HF_HOME=%ROOT%\.work\cache\huggingface"
set "HF_HUB_CACHE=%HF_HOME%\hub"
set "HUGGINGFACE_HUB_CACHE=%HF_HUB_CACHE%"
set "HF_ASSETS_CACHE=%HF_HOME%\assets"
set "HUGGINGFACE_ASSETS_CACHE=%HF_ASSETS_CACHE%"
set "HF_XET_CACHE=%HF_HOME%\xet"
set "PIP_CACHE_DIR=%ROOT%\.work\cache\pip"
set "TIKTOKEN_CACHE_DIR=%ROOT%\.work\cache\tiktoken"
set "CUDA_CACHE_PATH=%ROOT%\.work\cache\cuda"
set "XDG_CACHE_HOME=%ROOT%\.work\cache\xdg"
set "XDG_DATA_HOME=%ROOT%\.work\data"
set "PATH=%ROOT%\.work\tools;%ROOT%\.work\tools\uv;%ROOT%\.work\tools\uv\bin;%ROOT%\.work\tools\git\cmd;%PATH%"

set "BOOTSTRAP="
if "%CMD%"=="" set "BOOTSTRAP=1"
if /i "%CMD%"=="setup" set "BOOTSTRAP=1"
if /i "%CMD%"=="doctor" set "BOOTSTRAP=1"

if not defined BOOTSTRAP goto environment
if /i "%CMD%"=="doctor" if exist "%ROOT%\.venv\Scripts\python.exe" goto environment
if "%CMD%"=="" if exist "%ROOT%\.runtime\plan.json" if exist "%ROOT%\.venv\Scripts\python.exe" if exist "%ROOT%\.work\upstream\polystrata\terminal\serve\server.py" goto environment
where uv.exe >nul 2>&1
if errorlevel 1 (
  powershell.exe -NoProfile -NonInteractive -File "%ROOT%\windows\setup\bootstrap.ps1" -Tool uv
  if errorlevel 1 goto fail
)
if exist "%ROOT%\.work\upstream\polystrata\terminal\serve\server.py" goto environment
where git.exe >nul 2>&1
if errorlevel 1 (
  powershell.exe -NoProfile -NonInteractive -File "%ROOT%\windows\setup\bootstrap.ps1" -Tool git
  if errorlevel 1 goto fail
)

:environment
if exist "%ROOT%\.venv\Scripts\python.exe" goto check_venv
if not defined BOOTSTRAP goto not_installed
if exist "%ROOT%\.venv" goto broken_venv
call :make_venv
if errorlevel 1 goto fail
goto run

:check_venv
"%ROOT%\.venv\Scripts\python.exe" -c "import sys" >nul 2>&1
if errorlevel 1 goto broken_venv
"%ROOT%\.venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) and sys.maxsize > 2**32 else 1)" >nul 2>&1
if errorlevel 1 goto bad_python
goto run

:run
"%ROOT%\.venv\Scripts\python.exe" -X utf8 -m windows.setup %*
set "RC=%ERRORLEVEL%"
if defined SHOW_PAUSE goto pause_exit
exit /b %RC%

:pause_exit
echo.
pause
exit /b %RC%

:make_venv
set "UV_EXE="
if exist "%ROOT%\.work\tools\uv.exe" set "UV_EXE=%ROOT%\.work\tools\uv.exe"
if not defined UV_EXE (
  for /f "delims=" %%I in ('where uv.exe 2^>nul') do if not defined UV_EXE set "UV_EXE=%%I"
)
if not defined UV_EXE (
  echo [错误] 未找到 uv，无法创建独立 Python 3.12 环境。
  echo 请安装 uv 并确保 uv.exe 在 PATH 中，或把 uv.exe 放到 "%ROOT%\.work\tools\uv.exe" 后重试。
  echo 已有同步好的独立 .venv（Python 3.12）时可直接复用。
  exit /b 1
)
echo 正在用 uv 创建独立 Python 3.12 环境 .venv ...
"%UV_EXE%" venv --python 3.12 "%ROOT%\.venv"
if errorlevel 1 (
  echo [错误] 创建 .venv 失败。请检查网络后重试；Python 与缓存只写入 "%ROOT%\.work"。
  exit /b 1
)
exit /b 0

:cd_fail
echo [错误] 无法切换到脚本所在目录："%~dp0"
exit /b 1

:bad_python
echo [错误] 已有 .venv 的 Python 版本不受支持（需要 64 位 Python 3.11–3.13，推荐 3.12）。
echo 请手动改名或删除 "%ROOT%\.venv" 后重新运行 MoE-Turbo.cmd setup（不会自动删除）。
if defined SHOW_PAUSE pause
exit /b 1

:broken_venv
echo [错误] 已有 .venv 无法运行或缺少 python.exe（可能被移动或损坏）。
echo 请手动改名或删除 "%ROOT%\.venv" 后重新运行 MoE-Turbo.cmd setup（不会自动删除）。
if defined SHOW_PAUSE pause
exit /b 1

:not_installed
echo [错误] 尚未完成安装（缺少 "%ROOT%\.venv\Scripts\python.exe"）。
echo 请先运行 MoE-Turbo.cmd setup，或直接双击 MoE-Turbo.cmd。
exit /b 1

:fail
if defined SHOW_PAUSE pause
exit /b 1

:usage
echo 用法: MoE-Turbo.cmd [命令] [参数]
echo.
echo   （不带参数）    首次自动安装，之后启动本地服务
echo   setup           安装/校验依赖、上游源码、引擎和模型资产
echo                   可选: --reuse DIR  复用已有模型目录（可重复）
echo                         --no-download  资产缺失时不联网下载
echo                         --stock        跳过本地编译，使用锁定 stock CUDA 引擎
echo   rebuild         应用本地源码和补丁并增量编译 CUDA 引擎（请先 stop）
echo   doctor          检查环境并给出缺失项的处理建议
echo   start           启动本地服务
echo   stop            停止本地服务
echo   status          查看服务状态和访问地址
echo   desktop         在 Windows 桌面创建启动/关闭服务快捷方式
echo   bench [参数]    运行离线基准（需先 stop；参数传给 windows.launch bench）
echo   bench --acceptance  单请求 16K 速度验收与原始记录
echo   fill [参数]     完整上下文冷前向与越界检查，需先 stop
echo   help            显示本帮助
exit /b 0
