#!/bin/bash
# Headless/performance host tuning for the single-GPU Qwen4 server (run as root; applied at every boot by qwen4-tune.service).
# - CPU governor = performance (the cold-expert path runs on 24 CPU threads)
# - NVIDIA persistence mode on (no driver re-init stalls)
# Desktop sessions on the dGPU hold ~0.5 GiB of VRAM: run `systemctl set-default multi-user.target`
# (revert: `systemctl set-default graphical.target`).
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > "$g" 2>/dev/null || true; done
nvidia-smi -pm 1 >/dev/null 2>&1 || true
