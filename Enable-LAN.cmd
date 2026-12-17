@echo off
setlocal DisableDelayedExpansion
title Qwen4 - LAN
call "%~dp0Qwen4.cmd" lan on
set "rc=%errorlevel%"
pause
exit /b %rc%
