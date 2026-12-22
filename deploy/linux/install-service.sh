#!/bin/bash
# usage: sudo deploy/linux/install-service.sh [repo-dir] [python]
set -euo pipefail
REPO="$(cd "${1:-$(dirname "$0")/../..}" && pwd)"
PY="${2:-$REPO/../venv/bin/python}"
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"   # keep the venv path: do not resolve the symlink
USR="${SUDO_USER:-$USER}"
D="$(dirname "$0")"
install -d /opt/qwen4 && install -m 755 "$D/tune-host.sh" /opt/qwen4/tune-host.sh
install -m 644 "$D/qwen4-tune.service" /etc/systemd/system/qwen4-tune.service
sed -e "s|__USER__|$USR|; s|__REPO__|$REPO|; s|__PYTHON__|$PY|" "$D/qwen4-responses.service" > /etc/systemd/system/qwen4-responses.service
systemctl daemon-reload
systemctl reset-failed qwen4-responses 2>/dev/null || true
systemctl enable qwen4-tune.service qwen4-responses.service
systemctl restart qwen4-tune.service
systemctl restart qwen4-responses.service
systemctl set-default multi-user.target
echo "installed; logs: journalctl -u qwen4-responses -f  |  $REPO/runtime/server.log"
