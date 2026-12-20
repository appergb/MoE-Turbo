#!/usr/bin/env bash
# One-command macOS -> Windows RTX 4070 remote production deployer
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WIN_USER_HOST="${QWEN_WIN_HOST:-}"
WIN_INSTALL_DIR="${QWEN_WIN_DIR:-}"
BIND_HOST="${QWEN_BIND_HOST:-}"
PORT="${QWEN_PORT:-}"
CONTEXT="${QWEN_CONTEXT:-}"
OPEN_LAN_PORT="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) WIN_USER_HOST="$2"; shift 2 ;;
    --install-dir) WIN_INSTALL_DIR="$2"; shift 2 ;;
    --bind-host) BIND_HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --context) CONTEXT="$2"; shift 2 ;;
    --open-lan-port) OPEN_LAN_PORT="1"; BIND_HOST="0.0.0.0"; shift ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$WIN_USER_HOST" ]]; then
  echo "Usage: $0 --host <user@windows-ip> [--install-dir <path>] [--bind-host <ip>] [--port <N>] [--context <N>] [--open-lan-port]" >&2
  echo "Or set QWEN_WIN_HOST=<user@windows-ip>. Note: omit --context to read config/context.txt on every restart." >&2
  exit 1
fi

TARGET_IP="${WIN_USER_HOST#*@}"
echo "=== [1/4] Probing SSH connectivity to Windows RTX 4070 ($WIN_USER_HOST) ==="
if ! nc -zv -G 4 "$TARGET_IP" 22 >/dev/null 2>&1; then
  cat >&2 <<EOF
[BLOCKER] Cannot reach TCP port 22 on $TARGET_IP from macOS.
Checklist on the Windows RTX 4070 laptop:
  1. Wake the laptop and plug in AC power (ensure it is connected to your Wi-Fi/LAN).
  2. Run 'ipconfig' in PowerShell to confirm its IPv4 address (if DHCP changed it, pass --host MR@<NEW_IP>).
  3. Run once in Administrator PowerShell to enable OpenSSH & prevent AC sleep:
       Start-Service sshd; Set-Service sshd -StartupType Automatic
       New-NetFirewallRule -Name "Qwen4-OpenSSH-LAN" -DisplayName "OpenSSH LAN" -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22 -Profile Private,Domain -ErrorAction SilentlyContinue
       powercfg /change standby-timeout-ac 0; powercfg /change hibernate-timeout-ac 0
EOF
  exit 2
fi

echo "=== [2/4] Packaging clean production release bundle from $REPO_ROOT ==="
TMP_BUNDLE="$(mktemp -t qwen4_prod_bundle).tar.gz"
trap 'rm -f "$TMP_BUNDLE"' EXIT

COPYFILE_DISABLE=1 tar -czf "$TMP_BUNDLE" --exclude='__pycache__' --exclude='*.pyc' -C "$REPO_ROOT" \
  serve.py \
  local.py \
  Qwen4.cmd \
  client_example.py \
  DEPLOYMENT.md \
  config.md \
  benchmarks \
  qwen_local \
  setup_tools \
  native/build-info.json \
  config/context.txt \
  deploy \
  tests

echo "=== [3/4] Uploading bundle & locating Windows Qwen4-8G-Turbo directory ==="
scp -o ConnectTimeout=10 "$TMP_BUNDLE" "${WIN_USER_HOST}:C:/Users/Public/qwen4_prod_bundle.tar.gz"

LAN_SWITCH=""
if [[ "$OPEN_LAN_PORT" == "1" ]]; then
  LAN_SWITCH="-OpenLanPort"
fi
CONTEXT_ARG=""
if [[ -n "$CONTEXT" ]]; then
  CONTEXT_ARG="-Context ${CONTEXT}"
fi
INSTALL_OVERRIDES=""
if [[ -n "$BIND_HOST" ]]; then INSTALL_OVERRIDES+=" -BindHost ${BIND_HOST}"; fi
if [[ -n "$PORT" ]]; then INSTALL_OVERRIDES+=" -Port ${PORT}"; fi

ssh -o ConnectTimeout=10 "$WIN_USER_HOST" "powershell -NoProfile -ExecutionPolicy Bypass -Command \"
  \\\$ErrorActionPreference = 'Stop'
  \\\$Target = '${WIN_INSTALL_DIR}'
  if (-not \\\$Target) {
    \\\$Candidates = @(
      'D:\\model\\release\\Qwen4-35B-A3B-Q4_K_M-Win64',
      'D:\\Qwen4\\Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64',
      'C:\\Qwen4\\Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64',
      \\\"\\\$env:USERPROFILE\\Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64\\\",
      \\\"\\\$env:USERPROFILE\\Desktop\\Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64\\\"
    )
    foreach (\\\$C in \\\$Candidates) {
      if ((Get-ChildItem -Path (Join-Path \\\$C 'lowbit\\poly') -Filter 'qwen4-sm*.exe' -File -ErrorAction SilentlyContinue | Select-Object -First 1) -and (Test-Path (Join-Path \\\$C 'python\\python.exe'))) { \\\$Target = \\\$C; break }
    }
    if (-not \\\$Target) {
      foreach (\\\$Drive in @('D:\\', 'C:\\', 'E:\\')) {
        if (Test-Path \\\$Drive) {
          \\\$Matches = Get-ChildItem -Path \\\$Drive -Filter 'qwen4-sm*.exe' -Recurse -Depth 5 -ErrorAction SilentlyContinue
          foreach (\\\$Found in \\\$Matches) {
            \\\$RootCand = \\\$Found.Directory.Parent.Parent.FullName
            if (Test-Path (Join-Path \\\$RootCand 'python\\python.exe')) { \\\$Target = \\\$RootCand; break }
          }
          if (-not \\\$Target -and \\\$Matches) { \\\$Target = \\\$Matches[0].Directory.Parent.Parent.FullName }
          if (\\\$Target) { break }
        }
      }
    }
  }
  if (-not \\\$Target -or -not (Get-ChildItem -Path (Join-Path \\\$Target 'lowbit\\poly') -Filter 'qwen4-sm*.exe' -File -ErrorAction SilentlyContinue | Select-Object -First 1)) {
    throw 'Could not auto-detect Qwen4 installation directory containing a lowbit\\poly\\qwen4-sm*.exe engine. Re-run with --install-dir D:\\path\\to\\Qwen4'
  }
  Write-Host ('Found Windows Qwen4 installation: ' + \\\$Target) -ForegroundColor Cyan

  # Backup existing Python runtime scripts
  \\\$BackupDir = Join-Path \\\$Target ('.backup-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
  New-Item -ItemType Directory -Force -Path \\\$BackupDir | Out-Null
  foreach (\\\$Item in @('serve.py', 'local.py', 'qwen_local')) {
    \\\$Src = Join-Path \\\$Target \\\$Item
    if (Test-Path \\\$Src) { Copy-Item -Recurse -Force \\\$Src \\\$BackupDir }
  }

  # Remove obsolete legacy scripts
  \\\$Obsolete = @(
    'run.py','measure.py','qwen_local\\resume.py','qwen_local\\subagent.py','tests\\test_subagent.py',
    'desktop.py','Install-Shortcuts.ps1','Run-Qwen4.cmd','qwen_local\\lan.py','Enable-LAN.cmd',
    'Test-LAN.ps1','setup_tools\\lan_firewall.ps1','tests\\test_lan.py','Extract-Portable.ps1',
    'Apply-Update.ps1','Install-From-HuggingFace.ps1','setup_tools\\portable.py',
    'setup_tools\\portable.md','setup_tools\\portable_example.py','SHA256SUMS.txt'
  )
  foreach (\\\$Rel in \\\$Obsolete) {
    \\\$P = Join-Path \\\$Target \\\$Rel
    if (Test-Path \\\$P) { Remove-Item -Force \\\$P }
  }

  # Preserve user-edited config\context.txt across upgrades
  \\\$CtxFile = Join-Path \\\$Target 'config\\context.txt'
  \\\$CtxBackup = ''
  if (Test-Path \\\$CtxFile) {
    \\\$CtxBackup = [System.IO.Path]::GetTempFileName()
    Copy-Item -Force \\\$CtxFile \\\$CtxBackup
  }

  tar -xzf 'C:\\Users\\Public\\qwen4_prod_bundle.tar.gz' -C \\\$Target
  Remove-Item -Force 'C:\\Users\\Public\\qwen4_prod_bundle.tar.gz'

  if (\\\$CtxBackup) {
    Move-Item -Force \\\$CtxBackup \\\$CtxFile
  }

  & (Join-Path \\\$Target 'deploy\\Install-WindowsProduction.ps1') -InstallDir \\\$Target ${INSTALL_OVERRIDES} ${CONTEXT_ARG} ${LAN_SWITCH}
\""

echo "=== [4/4] Windows RTX 4070 Production Deployment Complete! ==="
