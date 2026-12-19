@echo off
setlocal
set "ROOT=%~dp0"
if exist "%ROOT%python\python.exe" (
    "%ROOT%python\python.exe" -B -E -s -X utf8 "%ROOT%local.py" %*
) else (
    python -B -X utf8 "%ROOT%local.py" %*
)
