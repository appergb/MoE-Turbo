# MoE-Turbo Windows 10/11 一键安装与使用

本指南只覆盖 Windows 10/11 x64 的本地安装与启动。普通用户把项目放在 `D:\MoE-Turbo`，双击
`MoE-Turbo.cmd` 即可；也可以在命令提示符里执行 `MoE-Turbo.cmd setup / doctor / start / stop / status / bench`。

普通启动默认使用 256K 上下文。完整 1M 仍保留，但需要显式计划或 `fill --context 1048576`，不会在普通启动时自动打开。
默认加载本地 `qwen4-35b-a3b-heretic-v3`（Heretic-v3 UD-Q4_K_XL）资产。

设计约定：

- 测试机的全部工作都放在 `D:\MoE-Turbo`。分发给其他电脑时以脚本目录为根，支持没有 D 盘的设备。
- 临时目录、下载、缓存、编译产物、Python 环境和模型数据全部放在根目录内，不写其他磁盘，不需要管理员权限，
  不修改系统设置或用户环境变量。
- 已有安装会复用，不重复下载；已有 `.venv`、上游源码、引擎目录、`.runtime\plan.json`、`.runtime\accounts.json`
  以及模型资产都不会被自动覆盖或删除。
- 不会自动安装或代用户接受需要许可的系统软件（Visual Studio Build Tools、CUDA Toolkit、显卡驱动等）；
  缺少工具时会给出可执行的诊断与处理建议。
- 资产下载复用现有命令 `python -m models.qwen4_35b_a3b.assets --root .runtime/model [--reuse DIR] [--download]`。

## 1. 快速开始

1. 将项目放在本机可写、路径不含空格的目录，例如 `D:\MoE-Turbo`。没有 D 盘时，可选其他本机盘符。
2. 双击 `MoE-Turbo.cmd`（等价于不带参数运行）。
   - 首次运行会自动完成安装，然后启动本地服务；安装过程中控制台会显示进度。
   - 已安装完成后再次双击会直接启动服务（如果服务已在运行则显示访问地址）。
3. 或使用命令行子命令：

```bat
MoE-Turbo.cmd setup
MoE-Turbo.cmd doctor
MoE-Turbo.cmd start
MoE-Turbo.cmd status
MoE-Turbo.cmd stop
MoE-Turbo.cmd bench
MoE-Turbo.cmd help
```

在项目目录的命令提示符或 PowerShell 中可直接执行 `MoE-Turbo.cmd setup`（PowerShell 可写 `.\MoE-Turbo.cmd setup`）。

## 2. 命令说明

| 命令 | 作用 |
| --- | --- |
| 不带参数 | 若检测到已安装（依赖、源码、引擎、已校验资产齐全）则直接 `start`；否则自动 `setup` 后再 `start`。结束时暂停窗口，便于查看地址或错误。 |
| `setup` | 幂等安装/修复：独立 `.venv` 与 `uv sync --frozen` → 硬件探测与后端选择 → 锁定上游源码 → 引擎 → Heretic-v3 资产 → 摘要。 |
| `doctor` | 检查系统、可用空间、依赖、源码、硬件、后端、编译工具、引擎、视觉程序、模型和服务。遇到阻断问题时返回 1。若项目还没有 Python 环境，批处理可能先联网引导 uv、Git 和 Python，并创建 `.venv`。 |
| `start` | 启动后台本地服务并等待就绪，输出面板/API 地址与日志、凭据位置。服务已在运行时只显示状态。 |
| `rebuild` | 从当前工作目录重新应用原生源码与补丁，用 MSVC 和 CUDA 增量编译，保持权重及运行计划不变。 |
| `stop` | 停止后台本地服务。 |
| `status` | 查看服务阶段、地址、日志和凭据路径。 |
| `desktop` | 在 Windows 桌面生成启动和关闭服务的 EXE 快捷方式。包装器保存在项目内的 `.runtime\\desktop-shortcuts`，不会写入系统目录。 |
| `bench` | 请先 `stop`。未指定 `--plan` 时使用本机计划，默认关闭前缀复用。可用 `--plan` 指定独立基准配置。结果写入 `reports\<名称>.jsonl`。 |
| `fill` | 使用 `--plan` 或 `--context` 检查满窗冷前向与最大位置加一的拒绝行为。先执行 `stop`。不生成答案，召回通过 `bench --tasks recall-object` 独立验证。 |
| `help` | 显示帮助。 |

`setup` 可选参数：

- `--reuse DIR`：从已有模型目录复用资产（可重复指定）。复用使用硬链接，因此 `DIR` 需与工作目录在同一卷；
  已有目录中校验通过的资产会被复用，不会重新下载。
- `--no-download` 只校验或复用本地模型资产。与 `--reuse` 同用时，硬链接无需再为模型预留第二份空间。工具、依赖、上游源码或引擎缺失时，安装过程仍可能联网。
- `--stock`：跳过本地 MSVC+CUDA 编译，直接使用锁文件锁定的 stock CUDA 引擎（已有 `build\native` 仍优先复用）。

### 本地增量编译

将自定义算子放在对应功能目录，由 `upstream/prepare.py` 把适配代码装入锁定版本的外部引擎。直接编辑临时引擎目录可能与补丁的输入校验冲突。更新原生文件时使用下列命令。

```powershell
.\MoE-Turbo.cmd stop
.\MoE-Turbo.cmd rebuild
.\MoE-Turbo.cmd doctor
```

若替换已应用的同名补丁，旧源码可能无法通过新补丁的输入校验。遇到 `diverged before` 时请保留本地修改。停服后将 `.work\upstream\polystrata` 整体改名备份，运行 `.\MoE-Turbo.cmd setup` 重新获取锁定源码，再运行 `.\MoE-Turbo.cmd rebuild`。重新获取源码需要网络，已通过校验的权重仍可复用。

更新期间会持有本机服务锁。编译所需的 Git、MSVC、Windows SDK、NVCC、CMake 和 Ninja 需已就绪。编译日志写入 `.work\logs\setup-build.log`。如果编译中断、失败或缺少必需产物，更新流程会尝试还原推理程序、视觉程序、专家配置和可选的全词表导出器。若某个文件被占用而无法恢复，错误信息会给出完整备份的目录。运行配置、自定义权重和评测记录独立保留。

### 本机硬件校准

本地原生引擎的 `setup` 和 `rebuild` 成功后会补齐缺失或与本机不匹配的主存、显卡传输校准。有效记录直接复用。显式 `--stock`、其他后端、启动和评测均不触发自动校准。校准会使用服务锁，已有服务占用时跳过。请在离线测试和直接 Python 推理结束后再操作。

如需主动重测，在项目目录运行以下 PowerShell 命令。

```powershell
.\.venv\Scripts\python.exe -m windows.launch calibrate
```

缺失或为空的校准程序由安装所用的 MSVC、CMake 和 Ninja 按需编译到 `build\contracts`。显卡传输测试还需要 CUDA Toolkit。有效结果分别写入 `.runtime\calibration.json` 与 `.runtime\transfer_calibration.json`。校准失败不会回滚已完成的引擎安装，未通过校验的数据不会用于推荐。原有 `.runtime\plan.json`、权重及评测记录保持不变。

`bench` 示例：

```bat
MoE-Turbo.cmd stop
MoE-Turbo.cmd bench --tasks code --lengths 2048 --limit 64
```

## 3. 安装流程与目录

安装期间会在根目录内创建并使用以下位置：

```text
D:\MoE-Turbo\
  MoE-Turbo.cmd                  一键入口（薄批处理）
  windows\setup\                 安装与诊断逻辑（仅依赖标准库的入口层）
  .venv\                         独立 Python 环境（Python 3.12；由 uv 创建）
  .work\
    tmp\                         TMP / TEMP，全部临时文件
    cache\uv\                    uv 缓存
    python\                      uv 下载的独立 Python（不写其他盘）
    cache\huggingface\           HF_HOME（模型下载元数据/缓存）
    cache\downloads\             锁定引擎压缩包缓存（按 SHA-256 复用）
    cache\cuda\                  nvcc / CUDA 编译缓存（CUDA_CACHE_PATH）
    cache\pip\、cache\tiktoken\  其他缓存
    cuda\                        锁定的 NVIDIA CUDA 运行库（stock 引擎需要）
    upstream\polystrata\         由 upstream\prepare.py 准备的锁定上游源码
    logs\                        provider.log、setup-build.log 等日志
  build\
    native\                      本地 MSVC+CUDA 构建（优先）
    upstream\                    stock CUDA 引擎（缺少编译器时的回退）
    llama-cpu\ / llama-vulkan\   upstream\llama.toml 锁定的 llama.cpp 引擎
    llama\                       llama-cuda 锁定引擎（仅在 plan 显式指定时）
  .runtime\
    model\                       模型资产（encoder / weights / vision / draft 等）
    plan.json                    运行计划；仅不存在时写入默认 {"backend": ...}
    accounts.json                本地 API 密钥（首次启动自动生成）
    setup-assets.json            本安装器的资产摘要校验记录（避免重复校验/下载）
  reports\                       基准报告
```

环境隔离通过为本进程和子进程设置临时/缓存/下载变量实现，包括 `TMP`、`TEMP`、`UV_CACHE_DIR`、
`UV_PYTHON_INSTALL_DIR`、`UV_PROJECT_ENVIRONMENT`、`HF_HOME`、`PIP_CACHE_DIR`、`TIKTOKEN_CACHE_DIR`、
`CUDA_CACHE_PATH`、`PYTHONUTF8=1`、`PYTHONNOUSERSITE=1`；并移除 `PYTHONHOME`/`PYTHONPATH` 干扰。
不调用 `setx`，不写注册表，不需要管理员。

### 3.1 Python 环境

- 批处理启动时若 `.venv\Scripts\python.exe` 不存在，会在根内查找 `uv.exe`：优先
  `.work\tools\uv.exe`，其次 PATH 中的 `uv`，执行 `uv venv --python 3.12 .venv`（uv 下载的独立 Python
  存放在 `.work\python`）。
- 之后由 `windows.setup` 执行 `uv sync --frozen --python .venv\Scripts\python.exe` 同步 `uv.lock` 锁定依赖
  （包含开发依赖中的 `cmake`/`ninja`，供本地构建使用）。
- 已有独立 `.venv`（64 位 Python 3.11–3.13，推荐 3.12）会直接复用，不删除、不重建；如果 `.venv` 损坏、
  不是 64 位或版本不兼容，会给出明确提示，由用户手动改名或移除。
- 首次安装缺少 uv 时，启动器会获取 [uv 官方发行包](https://github.com/astral-sh/uv/releases/tag/0.14.0)，按 `windows/setup/tools.json` 校验 SHA-256，解压到项目内的 `.work/tools/uv`。已有工具优先使用，不修改系统 PATH。


### 3.2 锁定上游源码

- 源码固定位置：`.work\upstream\polystrata`，由现有 `upstream\prepare.py` 按 `upstream\polystrata.toml`
  锁定提交获取并应用补丁（`upstream\patches\` 与 `inference/` 头文件）。
- 目录已存在且包含 `terminal\serve\server.py` 时直接复用，不拉取、不覆盖用户修改。
- 若 Git 和上游代码都缺失，启动器按同一份摘要清单下载 [Git for Windows 发布的 MinGit](https://github.com/git-for-windows/git/releases/tag/v2.56.1.windows.2)，仅在项目目录内使用。

### 3.3 引擎选择

后端按 `inference/placement/plan.py` 的规则选择（与运行时 `recommend()` 一致）：

1. **NVIDIA CUDA 显卡**（显存 > 0，计算能力为 7.5 / 8.0 / 8.6 / 8.9 / 9.0 / 12.0 / 12.1）→ `poly` 后端：
   - **优先本地构建**：检测 MSVC（`cl.exe`、`vcvars64.bat` 或 `.work\tools\msvc\setup_x64.bat`）、CUDA
     `nvcc.exe`（`CUDA_PATH`、PATH、`MOE_NVCC`/`STRATA_NVCC` 或标准安装目录）以及 `.venv` 中的
     `cmake`/`ninja`。工具链齐全时调用现有 `windows\launch\build.cmd` 构建到 `build\native`
     （`strata-poly.exe`、`strata-vision.exe` 与 `profiles\qwen4exp-40x256.prof`），构建日志写入
     `.work\logs\setup-build.log`。可通过 `MOE_CUDA_ARCH`、`MOE_BUILD_JOBS`、`MOE_VCVARS` 调整。
   - **缺少编译器或本地构建失败时**：按 `upstream\polystrata.toml` 的 `[windows_cuda]` 下载锁定发行包
     （校验 SHA-256，缓存到 `.work\cache\downloads`），安全解压到 `build\upstream`（`strata-poly.exe`、
     `strata-vision.exe`、`profiles\qwen4exp-40x256.prof`、`BUILD.json`）；同时按 `cuda_packages` 把锁定的
     NVIDIA CUDA 运行库安装到 `.work\cuda`（不写系统目录）。
   - 已有完整 `build\native` 或 `build\upstream` 会复用，不重复构建/下载。
2. **非 NVIDIA 或非 CUDA 显卡** → 复用 `upstream\llama.toml`：
   - 检测到 Vulkan 运行库（`%SystemRoot%\System32\vulkan-1.dll`）且显卡名称匹配 Radeon/Intel/GeForce/NVIDIA
     时选 `llama-vulkan`，否则选 `llama-cpu`。
   - 按锁文件下载并校验对应 zip（`llama-cpu` → `build\llama-cpu`；`llama-vulkan` →
     `build\llama-vulkan`；`llama-cuda` → `build\llama`，仅在 `plan.json` 显式指定时使用），解压时校验
     `llama.dll` 摘要与锁文件 `dll_sha256` 一致。
   - 若 `plan.json` 显式指定 `"backend": "llama-cuda"`，安装对应锁定引擎。
   - llama.cpp 后端和缺少视频处理功能的预编译版本使用[独立 CPU 视觉程序](CPU_VISION.md)。
     安装器优先复用已验证的程序，其次尝试本地编译。缺少 MSVC 时可以下载项目内的便携工具链。

如果 `.runtime\plan.json` 不存在，安装器会写入默认 `{"backend": "<所选后端>"}` 以固定运行时选择；如果文件
已存在则原样保留，不修改用户配置。计划中的 `draft`、`drafter`、`quantization` 等键也会影响所需资产组。

### 3.4 模型资产（Heretic-v3）

- 默认模型固定为清单中的 `qwen4-35b-a3b-heretic-v3`。模型目录位于项目根目录下的 `.runtime\model`。
- 默认资产组：`encoder`、`weights`（UD-Q4_K_XL 两个分片，约 36 GB）、`vision`；当按推荐计划会使用
  `draft="dflash2"` 时还包括 `draft`（RadixArk DFlash2 草稿，约 0.8 GB）。`plan.json` 指定
  `"drafter": "dblaze"` 时下载 `dblaze`；指定 `"quantization": "q4-k-pure"` 时使用本地 `calibration` 组
  （本地参考文件不会自动下载，需用 `--reuse` 提供）。不会下载清单之外的组。
- 校验/下载全部委托现有模块：
  `python -m models.qwen4_35b_a3b.assets --root <根>\.runtime\model [--reuse DIR ...] [--download] <groups...>`。
- `.runtime\setup-assets.json` 记录已验证文件的元数据；再次运行 `setup` 时若文件元数据未变则跳过摘要计算与
  下载。文件被修改、损坏或大小不符时，模块会拒绝覆盖并报告具体文件路径，需要用户手动移走后重试。
- Hugging Face 下载的分片与缓存都在根目录内（`HF_HOME`、`TMP`）；中断后重新运行 `setup` 会续传/复用已完成的
  分片。项目所在卷空间不足（资产约 38 GB，加上引擎与缓存建议预留 45 GB）会在下载前提示。

## 4. 启动后的使用

- 首次 `start` 会在 `.runtime\accounts.json` 自动生成本地 API 密钥（`owner`）；三套 API 与面板的鉴权规则
  沿用现有服务实现。
- 默认地址（以 `status` 输出为准）：
  - 只读监控面板：`http://127.0.0.1:8090`
  - OpenAI 兼容 API：`http://127.0.0.1:8091/v1`
  - Anthropic API：`http://127.0.0.1:8092`
  - Gemini API：`http://127.0.0.1:8093`
- 服务在后台运行，日志写入 `.work\logs\provider.log`。`stop` 通过现有本机维护通道优雅停止。
- 源码内直接调用可参考 `docs\USAGE.md` 的 `moe_turbo.load()`。

## 5. 诊断与常见问题

运行 `MoE-Turbo.cmd doctor` 可一次查看所有检查项与处理建议（退出码非 0 表示有阻断项）。

| 现象 | 处理 |
| --- | --- |
| 未找到 `uv` | 安装 uv 并加入 PATH，或把 `uv.exe` 放到 `D:\MoE-Turbo\.work\tools\uv.exe`；或提供已同步依赖的独立 `.venv`（Python 3.12）。 |
| 已有 `.venv` 无法运行 / 版本不符 | 手动把 `.venv` 改名或移走后重新 `setup`；安装器不会自动删除。 |
| 缺少 `git`，上游源码准备失败 | 安装 Git for Windows 并确保 `git.exe` 在 PATH 中（或放到 `.work\tools\git\`），然后重新 `setup`；已有 `.work\upstream\polystrata` 会直接复用。 |
| 未找到 MSVC / CUDA 编译器 | `setup` 会按锁文件自动回退到 stock CUDA 引擎并安装锁定 CUDA 运行库；如需本地编译，请自行安装 Visual Studio 2022 “使用 C++ 的桌面开发”与 CUDA Toolkit（脚本不会自动安装或代接受许可），或提供 `.work\tools\msvc\setup_x64.bat`。 |
| CUDA 驱动版本过低 | CUDA 13 引擎需要 NVIDIA 驱动 580+；请从 NVIDIA 官网更新驱动。 |
| 未找到 Vulkan 运行库 | 更新显卡驱动；或在 `.runtime\plan.json` 中加入 `"backend": "llama-cpu"` 使用 CPU 路径。 |
| stock 引擎缺少 CUDA 运行库 | 重新运行 `setup`，从 `upstream\polystrata.toml` 的 `cuda_packages` 安装到 `.work\cuda`。 |
| 模型资产下载失败或磁盘不足 | 检查网络、代理与项目所在卷的剩余空间；中断后重跑 `setup` 会复用已完成分片；已有模型目录可用 `setup --reuse D:\已有模型`。 |
| 资产摘要不一致 | 安装器不会覆盖已有文件；按报错路径手动移走或替换该文件后重试（若疑似修改过模型文件，请恢复为锁定版本）。 |
| 路径包含空格 | 视觉处理临时目录不支持空格，请把项目移动到 `D:\MoE-Turbo` 后重新运行。 |
| 项目不在 D 盘 | 可以直接使用其他本机盘符。请保持项目目录可写，复用模型时选择同卷目录。 |
| 服务启动失败 | 查看 `status` 与 `.work\logs\provider.log` 末尾日志；先运行 `doctor` 排查依赖、引擎、资产与驱动。 |
| `bench` 提示服务正在运行 | 先运行 `MoE-Turbo.cmd stop`，再执行 `bench`。 |

重置某个组件时请手动处理对应目录（安装器不会自动删除）：例如要重建 stock 引擎可移走 `build\upstream`，
要重建本地引擎可移走 `build\native`，要重建上游源码可移走 `.work\upstream\polystrata`。
