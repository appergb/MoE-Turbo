@echo off
setlocal DisableDelayedExpansion
set "APP=%~dp0"
if not exist "%APP%python\python.exe" if exist "%APP%release\Qwen4-35B-A3B-Q4_K_M-Win64\python\python.exe" set "APP=%~dp0release\Qwen4-35B-A3B-Q4_K_M-Win64\"
set "PY=%APP%python\python.exe"
if not exist "%PY%" set "PY=%APP%.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Missing Python runtime. Extract the complete package first.
    exit /b 1
)
if "%~1"=="" goto start
"%PY%" -B -E -s -X utf8 "%APP%local.py" %*
exit /b %errorlevel%
:start
"%PY%" -B -E -s -X utf8 "%APP%local.py" start
exit /b %errorlevel%
