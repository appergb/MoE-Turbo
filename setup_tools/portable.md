# Qwen4-35B-A3B (Heretic-v3 Q4_K_Pure) - Windows Portable Package

Self-contained offline production inference package for **Uncensored Qwen4-35B-A3B (`heretic-v3`, surgical `Q4_K_Pure`)** with **1M (`1,048,576`) context length**, default reasoning effort **`xhigh`**, and **130+ tok/s** single-stream decode on 8 GB VRAM NVIDIA RTX 40-series (`SM89`) GPUs.

No Python installation and no CUDA Toolkit installation are required on the target Windows machine -- only a recent NVIDIA GPU driver (CUDA 12.8+ capable, R570+).

## System Requirements

- **OS**: Windows 10/11 64-bit (x86_64)
- **GPU**: NVIDIA RTX 40-series (`sm_89`, Ada Lovelace) with **>= 8 GB VRAM** (bundled `lowbit/poly/qwen4-sm89.exe` is compiled for `sm_89`; see `native/build-info.json` and `native/qwen4-sm89.patch` to rebuild for other GPU architectures)
- **NVIDIA Driver**: CUDA 12.8+ compatible driver (`nvidia-smi` reports CUDA Version >= 12.8)
- **CPU & RAM**: 16-32 threads (AVX2 / AVX-VNNI recommended) and **>= 32 GB system RAM** recommended (for pinned cold-expert mirroring, 8M-row PLE cache, and 1M dual-tier VMM host KV spillover)
- **Disk**: ~36 GB free space on an NVMe SSD

## Quick Start

1. Extract the complete archive using `tar -xf` (or 7-Zip). Avoid Windows Explorer's built-in extractor for ZIP64 archives > 4 GB:

   ```powershell
   tar -xf Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64.zip
   cd Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64
   ```

2. Verify all SHA-256 digests (weights, DFlash2 draft model, vision projector, tokenizer, and SM89 engine):

   ```powershell
   .\Qwen4.cmd check --full
   ```

3. Start the production inference service (OpenAI-compatible loopback API at `http://127.0.0.1:8051/v1`, default `effort=xhigh`, `1,048,576` context):

   ```powershell
   .\Qwen4.cmd start
   .\Qwen4.cmd status
   ```

4. Optional desktop one-click shortcuts (creates Start / Stop shortcuts on your Desktop, no logon task):

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\Install-Shortcuts.ps1
   ```

5. Optional interactive CLI chat or single-shot prompt:

   ```powershell
   .\Run-Qwen4.cmd
   .\Qwen4.cmd ask "Explain MVCC snapshot isolation in PostgreSQL."
   ```

6. Optional trusted-LAN sharing (opt-in, Bearer key + physical subnet Windows Firewall rule):

   ```powershell
   .\Enable-LAN.cmd
   # Or specify an adapter IPv4 explicitly:
   .\Qwen4.cmd lan on --address 192.168.1.100
   ```

   API keys and LAN config are generated per-machine in `%LOCALAPPDATA%\Qwen4Local\<install-id>\` and are never stored inside the package folder.

7. Stop the service cleanly and release VRAM:

   ```powershell
   .\Qwen4.cmd stop
   ```

## OpenAI-Compatible API Usage

- **Base URL**: `http://127.0.0.1:8051/v1` (or `http://<LAN_IP>:8051/v1` when LAN is enabled)
- **Model ID**: `Qwen4-35B-A3B`
- **Endpoints**: `/v1/chat/completions`, `/v1/responses`, `/v1/models`, `/v1/capabilities`, `/v1/ready`, `/v1/health`
- **Default Reasoning Effort**: `xhigh` (`default_max_output_tokens = 131072`), overridable per request with `reasoning_effort` (`none`, `low`, `high`, `xhigh`)
- **Sample client**: see `example.py` and `client_example.py`

## Architecture Highlights

- **Weights**: `lowbit/Heretic-v3-Q4_K_Pure` (all routed experts genuine 4.5-bit `Q4_K`, untouched `Q8_0` shared experts, untouched `Q6_K` `lm_head`, untouched `IQ4_NL` PLE shard 2)
- **Speculative Decoding**: DFlash2 Q4_0 block drafter (`--window 6`, 96K + special-token screen, `--leviathan --draw-temp 0.7`)
- **Prefix & Multi-Turn Caching**: In-RAM radix prefix cache (`512 MiB`) + RAM conversation cache (`2048 MiB`, 8 slots) + persistent disk spill (`24576 MiB` under `runtime/conv-cache`)
- **1M Context**: Exact dual-tier CUDA VMM `q8_0` KV cache (`32K` GDDR6 VRAM + host pinned RAM spillover up to `1,048,576` tokens) with VRAM-resident BF16 QSA `idx_pool`, single-pass `window=6` scorer, 64 MiB exact Q8 prefill staging, and `WIDE_MMA` decode
- **Vision & Document Input**: Resident `strata-vision.exe` daemon (`--threads 16`) + `mmproj-BF16.gguf` + L1 RAM / L2 disk (`runtime/vision-cache`) SHA-256 projection cache + PDF/Office/image/video input extractors
