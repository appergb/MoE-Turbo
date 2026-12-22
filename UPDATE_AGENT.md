# Agent 更新说明：把已有部署升级到 2026-12-22 生产版

本说明面向负责维护/升级本项目的另一个 Agent。目标：把已有代码、配置和原生引擎升级到当前 `main` 最新生产版，同时**保留现有 API Key、上下文配置、模型权重与运行数据**。

## 0. 先确认更新范围

先判断目标机器属于哪一种部署：

- **Linux 源码/服务部署**：仓库根目录有 `serve.py`、`config.md`、`lowbit/poly/qwen4-sm89`（或 `qwen4-sm<arch>`），由 systemd `qwen4-responses.service` 启动。
- **Windows 便携包/服务部署**：安装目录有 `Qwen4.cmd`、`lowbit/poly/qwen4-sm89.exe`、`config\context.txt`，可能由 `Qwen4ResponsesAPI` 服务/计划任务启动。

本次更新的核心性能优化在 **原生引擎补丁** 中：必须用最新 `native/qwen4-sm89.patch` 重新编译并替换引擎二进制，只更新 Python/配置不会获得分块常驻预填充和延迟 GR 写回优化。

## 1. 更新前保护（必须执行）

1. 备份当前仓库/安装目录中的：
   - `config/api_keys.txt`（**绝对不要覆盖、重新生成、打印或提交到 Git/云端**）
   - `config/context.txt`（用户可能自定义过上下文长度）
   - `config.md`（保留一份旧配置用于对比）
   - `native/build-info*.json` 与当前引擎二进制（用于回滚）
   - 如需保留：`runtime/` 下的会话缓存、响应记录、prefix/conversation cache
2. 确认服务当前状态；更新前尽量选无活跃生成时进行。Linux 上 `config/api_keys.txt` 权限保持 `600`。
3. 不要跨平台复制引擎：Linux 二进制不能放到 Windows，Windows `.exe` 也不能放到 Linux。

## 2. 更新代码

```bash
cd <REPO>
git fetch origin
git checkout main
git pull --ff-only origin main
git log -1 --oneline
```

确认仓库已包含以下文件/配置（2026-12-22 生产版特征）：

- `config.md`（统一运行时配置，`schema_version: 1`）
- `tools/lint_repo.py`、`benchmarks/performance_baseline.json`、`benchmarks/compare_baseline.py`
- `native/qwen4-sm89.patch`（sha256 应与 `native/build-info.json` 中 `patch_sha256` 一致）

Windows 便携包如无法直接 `git pull`，用 `deploy/push_to_windows.sh` 或手动同步仓库源码文件，但必须保留第 1 步的 `config/` 与权重目录。

## 3. 校验源码与配置

```bash
python -B -m unittest discover -s tests -v
python tools/lint_repo.py
```

预期：全部测试通过、`lint_repo: 0 problem(s)`。若缺依赖，先安装 `setup_tools/requirements-local.txt`。

检查/合并 `config.md` 的关键生产值（不要用旧环境变量覆盖它们；`setup_production()` 会清理 `QWEN_*` / `STRATA_*` 实验变量）：

- `server.parallel = 1`（当前生产单槽位，不要随意改成 >1；并发多槽尚未作为默认验证）
- `model.context_default = 262144`、`model.max_context = 1048576`、`model.ple = "q8_0"`、`model.draft = "df2"`
- `native.dense_requant = "off"`（无损 Q8_0 平面重排，不再使用 `q6_k`）
- `native.snap_dtype = "bf16"`、`native.checkpoint_dtype = "q8_0"`
- `native.kv_block_cache_threshold = 65536`、`native.kv_block_cache_size = 4096`、`native.kv_block_stage_above = 0`
- `native.environment_defaults.STRATA_POLY_READ_MIB = "512"`
- `native.environment_defaults.STRATA_POLY_STAGED_TILES = "8,16,32,64"`
- `native.environment_defaults.STRATA_POLY_HC_NATIVE = "1"`
- `native.environment_defaults.QWEN_KV_INDEX_BF16 = "1"`
- `native.environment_defaults.STRATA_POLY_DF2_SCREEN_VOCAB = "98304"`
- 其余 `environment_defaults` 保持仓库默认值

> Windows 32 GiB / 1M 上下文说明：`poly_command()` 会自动在该场景省略 `--kv-block-cache`（改用延迟映射的 CUDA VMM `cuda_vmm_device_host` KV），并把 `STRATA_POLY_MIRROR_MAX_GIB` 提到 16、`STRATA_POLY_MIRROR_LENT=0`、`STRATA_POLY_READ_MIB=128`，以保留约 14 GiB 的全量冷专家镜像。启动日志应显示全部 8497 个冷专家在 mirror 中；若仍看到 `partial pinned mirror: ... (cap 5.x GiB)`，说明启动环境仍在传 `--kv-block-cache` 或旧环境变量，请检查 `lowbit_engine.poly_command()` 是否为本版。

保留用户已有的 `config/context.txt`；若用户没有自定义，使用仓库默认的 `262144`（256K）。旧版环境变量（如 `QWEN_PARALLEL`、`QWEN_THREADS`）只作为显式 CLI/环境覆盖，生产优先以 `config.md` 为准。

## 4. 编译/更新原生引擎

### 4.1 Linux（推荐路径）

1. 准备 PolyStrata 上游源码 `5d1dc8a09b4fb8dacd18886c2c6e1a72d9dd0c30`，应用仓库补丁：

   ```bash
   git clone https://github.com/simplexai-labs/PolyStrata.git <POLYSTRATA_SRC>
   cd <POLYSTRATA_SRC>
   git checkout 5d1dc8a09b4fb8dacd18886c2c6e1a72d9dd0c30
   git apply --ignore-whitespace --recount <REPO>/native/qwen4-sm89.patch
   ```

   如果本机已有之前打补丁的 `PolyStrata-main` 源码树，先同步/重置到该上游 commit 后重新应用最新补丁，避免残留旧实验改动。

2. 编译并安装引擎（需要 CUDA 12.x、cmake>=3.24、ninja、gcc-13/g++-13；脚本会按本机 GPU 自动选择架构并更新 `native/build-info-linux*.json`）：

   ```bash
   cd <REPO>
   deploy/linux/build-engine.sh <POLYSTRATA_SRC> <REPO>
   ```

   产物应更新：
   - `lowbit/poly/qwen4-sm89`（或 `qwen4-sm<arch>`）
   - `lowbit/poly/strata-vision`
   - `native/build-info-linux.json` 与 `native/build-info-linux-sm<arch>.json` 中的 `installed_sha256`

   如脚本因本机环境失败，按脚本中的 CMake 参数手工构建，但必须保证最终二进制位于 `lowbit/poly/qwen4-sm<arch>`，且 `native/build-info-linux*.json` 的 `installed_sha256` 与实际文件 SHA-256 一致。

### 4.2 Windows

本仓库当前没有附带重新编译好的 Windows exe；不要在 Linux 上交叉覆盖 Windows 引擎。二选一：

- 在 Windows 上用 MSVC 14.44 + CUDA 12.8（`sm_89`）从同一 PolyStrata `5d1dc8a0...` + 最新补丁重新编译 `qwen4-sm89.exe`，放到 `lowbit\poly\qwen4-sm89.exe`，并把 `native\build-info.json` 的 `installed_sha256` 更新为实际 exe 的 SHA-256；
- 或暂时保留现有 Windows exe，只同步 Python/配置/文档；但这样不会获得本次原生引擎优化，且需验证旧 exe 接受新配置参数（启动失败则回滚）。

## 5. 启动/重启服务

### Linux systemd

```bash
sudo bash <REPO>/deploy/linux/install-service.sh <REPO> <PYTHON>
sudo systemctl restart qwen4-responses
systemctl is-active qwen4-responses
journalctl -u qwen4-responses -n 80 --no-pager
```

`<PYTHON>` 例如 `/home/<user>/qwen4/venv/bin/python`。确认日志出现引擎加载成功、监听 `8051`、无 `missing engine` / `package verify` 错误。

### Windows

优先用现有部署脚本从 Mac/Linux 推送（会自动保留 `config\api_keys.txt`、`config\context.txt` 并注册服务）：

```bash
cd <REPO>
./deploy/push_to_windows.sh --host <USER>@<WINDOWS_IP> --install-dir "<WINDOWS_INSTALL_DIR>"
```

若直接在 Windows 本机更新，将源码同步到安装目录后以管理员 PowerShell 运行：

```powershell
.\deploy\Install-WindowsProduction.ps1
```

### 本地手动启动（无 systemd 时）

```bash
python local.py stop
python local.py start
python local.py status
```

## 6. 验收清单

1. **健康检查**：

   ```bash
   curl -s http://127.0.0.1:8051/health
   curl -s http://127.0.0.1:8051/v1/ready
   ```

   应返回 ready，`engine` 为 `qwen4-sm89`，`engine_sha256` 与 `native/build-info*.json` 的 `installed_sha256` 一致，`quantization` 为 `Q4_K_Pure`。

2. **端到端验收（需要 API Key 时从环境变量读取，不要写入命令历史/文件）**：

   ```bash
   python deploy/Verify-Production.py --base-url http://127.0.0.1:8051 --api-key "$QWEN_API_KEY"
   ```

   `Verify-Production.py` 会自动探测认证模式：`GET /v1/models` 无 Key 返回 200 时判定为匿名部署并继续，返回 401 时则强制校验未认证请求必须 401。`--api-key` 在不启用认证的部署上可省略。Chat API（`/v1/chat/completions`）已按设计移除，仅保留 Responses API；手机端等旧客户端需要迁移到 `POST /v1/responses`。

3. **4 路 Agent 基准 + 基线门禁**：

   ```bash
   python benchmarks/agent_e2e.py \
     --base-url http://127.0.0.1:8051 --api-key "$QWEN_API_KEY" \
     --tasks coding,reasoning,tool_call --contexts "" --concurrency 4 \
     --output runtime/benchmarks/update-4way.json
   python benchmarks/compare_baseline.py --run runtime/benchmarks/update-4way.json --suite agent_4way
   ```

   所有任务 `quality_checks` 通过、门禁 `passed: true`。

4. **长上下文验收（256K 大海捞针）**：

   ```bash
   python benchmarks/agent_e2e.py \
     --base-url http://127.0.0.1:8051 --api-key "$QWEN_API_KEY" \
     --tasks long_context --contexts 256k --concurrency 1 \
     --output runtime/benchmarks/update-256k.json
   python benchmarks/compare_baseline.py --run runtime/benchmarks/update-256k.json --suite long_context_256k
   ```

   `needle_recalled: true`，TTFT/prefill 不劣于 `benchmarks/performance_baseline.json` 容差（5%）。

5. **参考性能（RTX 4070 Laptop 8GB Linux，空载/低抖动）**：
   - 短请求 decode 约 **157 tok/s**
   - 16K prefill 约 **5.33s**（约 3,070 tok/s）
   - 64K prefill 约 **19.28s**
   - 256K needle TTFT 约 **82.1s**，召回成功
   - 4 路并发 Agent 质量检查全通过（吞吐约 120–126 tok/s 汇总，单请求 decode 约 110–145 tok/s）

   主机负载、swap、其他进程会明显影响 prefill 时间；以 `compare_baseline.py` 门禁和 `needle_recalled` 为准。

6. 检查 `/v1/metrics` 与 `/dashboard` 正常返回；确认日志没有异常 `missing engine`、`verify`、OOM 或 CUDA 错误。

## 7. 回滚

如启动失败或验收不通过：

1. 恢复第 1 步备份的代码/引擎二进制/`config.md`（保留 `config/api_keys.txt` 与 `config/context.txt`）。
2. 重新运行 `deploy/linux/install-service.sh`（或 Windows `Install-WindowsProduction.ps1`）并重启服务。
3. 检查 `/health` 与日志确认旧版本恢复。

## 8. 禁止事项

- 严禁覆盖、重新生成、打印或提交 `config/api_keys.txt`、`.env`、任何 token/密码。
- 不要覆盖或删除模型权重 `lowbit/`、`Qwen4-35B-A3B/`、`python/`。
- 不要把 Linux 引擎二进制复制到 Windows 或反之。
- 不要为了“清理”删除 `runtime/`（含会话缓存与响应记录）除非用户明确要求。
- 不要默认开启 `server.parallel > 1`；当前生产验证是单槽 `parallel = 1`。
