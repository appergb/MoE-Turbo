# Production Deployment & Operations Guide

## Service Endpoints

- **Loopback API**: `http://127.0.0.1:8051/v1` (OpenAI-compatible `/v1/chat/completions`, `/v1/responses`, `/v1/models`, `/v1/capabilities`, `/v1/ready`, `/v1/health`)
- **Trusted LAN API**: `http://<LAN_IP>:8051/v1` (opt-in; authenticated via per-machine Bearer key in `%LOCALAPPDATA%\Qwen4Local\<install-id>\lan-key.txt`, restricted to the selected physical subnet)
- **Default Reasoning Effort**: `xhigh` (`131072` default max output tokens)
- **Default Model ID**: `Qwen4-35B-A3B`

## Engine Launch Profile (`lowbit/poly/qwen4-sm89.exe`)

The resident service runs `qwen4-sm89.exe` in solo full-graph mode (`--parallel 1`) for maximum single-stream decode speed (`130+ tok/s`) with:
- In-RAM radix prefix cache (`--radix-prefix --radix-fork-min 64 --shared-prefix-mib 512`)
- 8 parked multi-turn Agent conversations (`--conversation-cache-mib 2048 --conversation-cache-slots 8`)
- Persistent async disk conversation cache (`--conversation-cache-disk-dir runtime/conv-cache --conversation-cache-disk-mib 24576`)
- Full `1,048,576` (1M) exact dual-tier CUDA VMM `q8_0` KV context with VRAM-resident BF16 QSA `idx_pool` (`QWEN_KV_INDEX_BF16=1`), 64 MiB exact Q8 prefill staging (`QWEN_QSA_STAGE_MIB=64`), 256 MiB pinned residual cap (`STRATA_POLY_READ_MIB=256`), and wide masked-MMA decode (`STRATA_POLY_WIDE_MMA=1`, `STRATA_POLY_DF2_GEMM_TC=1`)
- Curated read-only expert profile (`STRATA_POLY_PROFILE_RO=1`, `lowbit/poly/profiles/heretic-v3-q4k-pure.prof`) and 8M-row persistent PLE cache (`lowbit/poly/ple-cache-q4k.bin`)

- Persistent resident `strata-vision.exe` daemon (`--threads 16`) with L1 RAM + L2 disk (`runtime/vision-cache/`) SHA-256 projection cache and BLAKE2b segment tokenization cache

## Verification & Operations

```powershell
# 1. Verify all pinned weights, engine binary, and tokenizer SHA-256 digests
.\Qwen4.cmd check --full

# 2. Start the resident production service (default parallel=1, effort=xhigh, 1M context)
.\Qwen4.cmd start

# 3. Check live health, counters, and LAN status
.\Qwen4.cmd status

# 4. Enable opt-in trusted LAN listener & firewall rule (generates local Bearer key)
.\Enable-LAN.cmd

# 5. Verify trusted LAN connectivity from the host or another LAN client
powershell -ExecutionPolicy Bypass -File .\Test-LAN.ps1 -Address <LAN_IP> -UseServerKey

# 6. Stop cleanly and release VRAM
.\Qwen4.cmd stop
```

## Windows 24x7 Production Service (Auto-Start at Boot)

For a persistent Windows production deployment with an authenticated `0.0.0.0:8051` listener and automatic restart at boot:

```powershell
# 1. Verify weights and engine, then register + start the Qwen4ResponsesAPI boot task
powershell -ExecutionPolicy Bypass -File .\deploy\Install-WindowsProduction.ps1 -InstallDir (Get-Location)

# 2. Add or revoke production API keys in config\api_keys.txt
.\deploy\Manage-ApiKeys.ps1 -Action list
.\deploy\Manage-ApiKeys.ps1 -Action add -Tenant primary
.\deploy\Manage-ApiKeys.ps1 -Action revoke -Match <prefix-or-tenant>

# 3. Re-run end-to-end acceptance checks
python -B .\deploy\Verify-Production.py --base-url http://127.0.0.1:8051 --api-key <YOUR_API_KEY>
```

The service is managed by `deploy\Watchdog-Server.ps1` (auto-restart on crash, rotating logs in `runtime\`) and stores the API key file at `config\api_keys.txt` (never commit it). Requests require `Authorization: Bearer <key>`; `/health` and `/v1/ready` remain public for liveness probes. If you prefer the legacy loopback-only + LAN-key flow, use `Qwen4.cmd start` / `Enable-LAN.cmd` instead.

## Notes

- Keep `STRATA_POLY_PROFILE_RO=1` enabled in production so large prefills do not overwrite `lowbit/poly/profiles/heretic-v3-q4k-pure.prof`.
- Never commit, package, or share `%LOCALAPPDATA%\Qwen4Local\` (`lan-key.txt`, `service.json`, `lan-private.pem`) or raw `<think>` transcripts.
