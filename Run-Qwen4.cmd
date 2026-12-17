@echo off
setlocal DisableDelayedExpansion
title Qwen4-35B-A3B - Heretic-v3 Q4_K_Pure (xhigh)
call "%~dp0Qwen4.cmd" chat
set "rc=%errorlevel%"
if not "%rc%"=="0" pause
exit /b %rc%
