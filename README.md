<div align="center">

<img src="assets/logo.svg" alt="Qwen4-8G-Turbo Logo" width="112" height="112" />

<h1>Qwen4-8G-Turbo</h1>

<p><strong>面向 Linux / Windows 的源码优先本地推理方案</strong><br />
Qwen4-35B-A3B（Heretic-v3 / Q4_K_Pure）+ PolyStrata 补丁引擎 + 参考 OpenAI 兼容网关</p>

<p>
  <a href="#交付方式"><strong>交付方式</strong></a>
  &nbsp;·&nbsp;
  <a href="#完整流程"><strong>完整流程</strong></a>
  &nbsp;·&nbsp;
  <a href="#4-自行接入或修改"><strong>自行接入与修改</strong></a>
  &nbsp;·&nbsp;
  <a href="community-builds/README.md"><strong>社区构建支持列表</strong></a>
  &nbsp;·&nbsp;
  <strong>简体中文</strong> / <a href="README_EN.md">English</a>
</p>

<p>
  <a href="https://github.com/appergb/Qwen4-8G-Turbo/stargazers"><img src="https://img.shields.io/github/stars/appergb/Qwen4-8G-Turbo?style=flat-square&logo=github&color=8957e5&label=stars" alt="GitHub Stars" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-16a34a?style=flat-square" alt="License" /></a>
  <img src="https://img.shields.io/badge/source%20first-Linux%20%7C%20Windows-0f172a?style=flat-square" alt="Source first: Linux and Windows" />
</p>

</div>

> [!IMPORTANT]
> 本仓库**不再提供官方预编译引擎、便携包或内置模型权重**。Linux 和 Windows 都从源码编译；权重由用户自备，或通过仓库内脚本从官方来源下载。原生引擎以固定上游源码 + 补丁的形式交付，你可以自行接入、修改和二次分发。

## 交付方式

| 部分 | 仓库提供什么 | 用户需要做什么 |
| --- | --- | --- |
| 参考服务与网关 | `serve.py`、`local.py`、`qwen_local/`、`config.md`、`config/context.txt` | 安装 Python 依赖后可直接使用，也可自行修改协议、界面或调度逻辑 |
| 原生引擎 | 固定 PolyStrata 上游提交、`native/qwen4-sm89.patch` 与构建脚本 | 在 Linux / Windows 自行编译出 `qwen4-sm<arch>` 与 `strata-vision` |
| 模型与辅助资产 | `setup_tools/fetch_lowbit.py` 的官方下载清单与 SHA-256 校验 | 运行脚本下载，或按目录布局自行准备权重；权重不会提交进 Git |
| 参考部署脚本 | `deploy/linux/`、`deploy/windows/`、`deploy/*.ps1` | 可选；用于 systemd、Windows 服务、HTTPS 反代等参考配置 |
| 社区支持列表 | `community-builds/` 模板、清单格式和审核流程 | 提交自己编译并验证通过的产物清单/下载地址与 PR |

当前参考集成面向 **Qwen4-35B-A3B Heretic-v3 Q4_K_Pure**，原生引擎目标为 NVIDIA **SM89**（参考环境 RTX 4070 Laptop 8GB，CUDA 12.x）。其它 GPU 架构可以自行调整补丁、编译参数和接入代码。

## 完整流程

下面是从干净仓库到可运行服务的完整步骤。更详细的参数、目录说明、Windows 服务与 API 示例见 [DEPLOYMENT.md](DEPLOYMENT.md)。

### 1. 获取源码

```bash
git clone https://github.com/appergb/Qwen4-8G-Turbo.git
cd Qwen4-8G-Turbo
```

仓库锁定上游 PolyStrata 提交和补丁哈希，信息在 [`native/build-info.json`](native/build-info.json)；原生改动在 [`native/qwen4-sm89.patch`](native/qwen4-sm89.patch)。

### 2. 准备权重（自备或官方下载）

**方式 A：使用官方下载脚本**

脚本从 Hugging Face / ModelScope 等官方上游仓库下载并校验 SHA-256，支持断点续传，Linux 和 Windows 通用：

```bash
python3 setup_tools/fetch_lowbit.py --list     # 查看全部 key 和目标路径
python3 setup_tools/fetch_lowbit.py            # 下载当前 heretic-v3 所需完整集合
python3 setup_tools/fetch_lowbit.py heretic heretic-ple ple --jobs 8
```

Windows 上用 `python setup_tools\fetch_lowbit.py` 即可。不传 key 时默认下载 `heretic`、`heretic-ple`、`ple`、`vision`、`df2`、`df2-cfg`、`profile`、`draft-vocab` 共 8 个文件。下载结果位于仓库根目录的 `lowbit/`。

**方式 B：自行准备权重**

把文件放到以下位置（文件名和相对路径需与参考集成一致）：

```text
lowbit/
├── Heretic-v3-Q4_K_Pure/
│   ├── Qwen4-35B-A3B-Uncensored-Heretic-v3-Q4_K_Pure-00001-of-00002.gguf
│   └── Qwen4-35B-A3B-Uncensored-Heretic-v3-Q4_K_Pure-00002-of-00002.gguf
├── Qwen4-35B-A3B-ngram-Q8_0.gguf
├── mmproj-BF16.gguf
├── poly/
│   ├── draft_vocab.bin
│   ├── profiles/heretic-v3-q4k-pure.prof
│   ├── qwen4-sm89           # 下一步编译生成的引擎（Windows 为 qwen4-sm89.exe）
│   └── strata-vision        # 下一步编译生成的视觉编码器（Windows 为 strata-vision.exe）
└── df2/
    ├── model.safetensors
    └── config.json
```

`lowbit/poly/ple-cache-*.bin` 是引擎运行时生成的行缓存，不需要预先下载。参考集成在 `qwen_local/package.json` 中固定了辅助文件与校验值；如果你更换了权重格式或文件，请自行修改 `qwen_local/lowbit_engine.py` / `package.json` 或直接接入引擎。

### 3. 编译原生引擎

**Linux**（需要 Git、Python 3、CUDA 12.x 开发工具包、CMake ≥ 3.24、Ninja、GCC/G++ 13）：

```bash
src="$(mktemp -d)/PolyStrata"
deploy/linux/prepare-source.sh "$src"
QWEN_CUDA_ARCH=89 QWEN_BUILD_JOBS=3 deploy/linux/build-engine.sh "$src"
```

产物：`lowbit/poly/qwen4-sm89`、`lowbit/poly/strata-vision`，以及 `native/build-info-linux*.json`（包含上游/补丁信息与引擎、视觉编码器的 SHA-256）。省略 `QWEN_CUDA_ARCH` 时脚本会尝试从 `nvidia-smi` 检测架构。准备脚本只创建新目录，并按 `native/build-info.json` 校验上游提交、补丁 SHA-256 和打完补丁后的源码树。

**Windows**（需要 Python 3、Git、CMake ≥ 3.24、Ninja、Visual Studio 2022 Build Tools/MSVC 14.44、Windows SDK、CUDA 12.8，建议在 x64 Native Tools / Developer PowerShell 中执行）：

```powershell
$src = Join-Path $env:TEMP "PolyStrata-qwen4"
.\deploy\windows\prepare-source.ps1 $src
.\deploy\windows\build-engine.ps1 $src -CudaArch 89
```

产物：`lowbit\poly\qwen4-sm89.exe`、`lowbit\poly\strata-vision.exe`，以及 `native\build-info-windows.json` 和 `native\build-info-windows-sm89.json`（包含上游/补丁信息与引擎、视觉编码器的 SHA-256）。

在 Linux 和 Windows 上，参考运行时都使用**当前平台**构建元数据中的 `installed_sha256` 校验引擎，并要求视觉编码器（`strata-vision` / `strata-vision.exe`）存在；视觉编码器不再固定为历史便携包哈希，Windows 也不再要求旧便携包中的固定 DLL/视觉二进制哈希。若尚未生成平台构建元数据，参考运行时仍要求引擎与视觉编码器文件存在，但**不会**拿仓库历史 Windows `native/build-info.json` 中旧 `.exe` 的 `installed_sha256` 来校验本地引擎；该文件只作为上游提交、补丁和源码树信息来源。建议始终使用构建脚本生成平台元数据。

> 修改了原生代码？请自行维护补丁或构建脚本，并让 `native/build-info-<platform>*.json` 的 `installed_sha256` 与实际二进制一致。也可以在社区构建清单中说明你的修改。

### 4. 自行接入或修改

本仓库提供的是**可运行的参考实现**，不是只能按固定方式使用的封闭产品。验证前或接入你自己的项目时，可以按需修改：

- **改配置**：`config.md` 统一管理服务、模型与原生参数；`config/context.txt` 控制上下文长度。修改配置前请阅读 `qwen_local/config.py` 的校验规则。
- **改引擎**：从 `native/qwen4-sm89.patch` 和 `deploy/{linux,windows}` 构建脚本出发，修改 C++/CUDA 源码、补丁或 CMake 参数，重新构建后让 `native/build-info-<platform>*.json` 的 `installed_sha256` 与实际二进制一致。
- **改接入**：`serve.py`、`qwen_local/`、`local.py` 都是普通 Python 源码。可以替换网关协议、鉴权、前端、调度策略，也可以直接调用 `qwen_local.lowbit_engine.poly_command()` 或原生引擎命令行，把它嵌入自己的应用。
- **改权重方案**：替换权重时同步调整 `qwen_local/lowbit_engine.py` 的路径/格式与校验清单；不要提交权重或密钥。

### 5. 安装依赖并验证参考服务

Linux：

```bash
python3 -m venv venv
venv/bin/python -m pip install -r setup_tools/requirements-local.txt
venv/bin/python -B local.py check --full
venv/bin/python -B local.py start --backend q4
```

Windows：

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r setup_tools\requirements-local.txt
.\venv\Scripts\python.exe -B local.py check --full
.\venv\Scripts\python.exe -B local.py start --backend q4
```

`check --full` 会校验权重、辅助文件、原生引擎/视觉文件与 tokenizer 结构；缺少文件时会列出缺失路径，并提示使用下载器和构建脚本补齐。第一次运行还需要创建 API Key 配置（秘密文件 `config/api_keys.txt` 不要提交）；也可以先在受信任本机用 `--allow-anonymous` 做最小验证。

服务默认监听配置中的 `0.0.0.0:8051`，接口前缀 `/v1`，模型名 `Qwen4-35B-A3B`。上下文长度由 [`config/context.txt`](config/context.txt) 控制（默认 `262144`，支持 `0`/`1m` 等写法），修改后重启服务生效。所有运行时配置以 [`config.md`](config.md) 为准。

基本使用（Windows 将 `venv/bin/python` 换成 `.\venv\Scripts\python.exe`）：

```bash
venv/bin/python -B local.py ask "用一句话介绍你自己"
venv/bin/python -B local.py ask --effort high --max-new 16384 --show-reasoning "解释一下 Q4_K_M"
venv/bin/python -B client_example.py --api-key <YOUR_API_KEY> --prompt "Hello"
```

`local.py ask` 会自动读取当前环境变量、托管服务生成的 Key 或 `config/api_keys.txt` 中的 Key。`client_example.py` 默认使用较稳妥的 `--effort high` 与 `--max-output-tokens 16384`；需要更长推理时再显式提高，例如 `--effort xhigh --max-output-tokens 131072`。若响应状态为 `incomplete`（通常是 `max_output_tokens` 用尽）且全部预算耗在 reasoning、没有最终正文，这不是服务崩溃，而是达到输出上限；`local.py ask` 与 `client_example.py` 都会给出明确提示，可提高 `--max-new` / `--max-output-tokens` 或降低 `--effort`。

验收示例：

```bash
python3 deploy/Verify-Production.py --base-url http://127.0.0.1:8051 --api-key <YOUR_API_KEY>
```

支持 OpenAI Responses、Chat Completions、Completions、Anthropic Messages 与 Gemini 兼容端点，完整协议、鉴权、流式错误处理和反向代理示例见 [DEPLOYMENT.md](DEPLOYMENT.md)。

### 6. 提交编译产物到支持列表

你可以把自己编译并验证通过的引擎提交到 [`community-builds/`](community-builds/README.md)，让其他用户参考或使用：

1. Fork 本仓库并创建分支。
2. 复制 [`community-builds/TEMPLATE.json`](community-builds/TEMPLATE.json) 为 `community-builds/<id>.json`，填写平台、GPU、工具链、源码提交/补丁哈希、产物 SHA-256/大小/公开下载地址及验证结果。
3. 将编译好的引擎/视觉编码器发布到你自己的 GitHub Release、Hugging Face 或其他公开 HTTPS 地址；**不要把权重、二进制或凭据提交进 Git**。
4. 在 PR 中说明构建环境和测试结果。提交前运行 `python3 tools/lint_repo.py` 与单元测试；维护者审核后合并到支持列表。

## 常见问题

- **`local.py ask` / 客户端显示空回复或 `Localhost: an empty reply ... 167366 tokens`？** 先看响应状态是否为 `incomplete`（`incomplete_details.reason=max_output_tokens`）。当模型把全部输出预算用于 reasoning、随后被截断时，服务端返回空正文/incomplete 属于预期行为，并非进程崩溃；`local.py ask` 与 `client_example.py` 会区分 reasoning-only 截断和部分正文截断并给出提示。提高 `--max-new` / `--max-output-tokens`，或把 `--effort` 降到 `high` / `low` 即可。
- **调用返回 HTTP 401？** 确认 `config/api_keys.txt`、`QWEN_API_KEYS_FILE` 或 `QWEN_API_KEY` 与服务启动时加载的 Key 一致；`local.py ask` 会自动读取这些配置。
- **`local.py check` / `start` 报缺少文件？** 按提示补齐 `lowbit/` 中的文件：权重用 `setup_tools/fetch_lowbit.py` 下载或按布局自备，引擎/视觉编码器用 `deploy/linux/build-engine.sh` 或 `deploy/windows/build-engine.ps1` 编译，然后重跑 `local.py check --full`。

## 目录速览

```text
config.md / config/context.txt    参考运行时配置
serve.py / local.py / qwen_local/ 参考 OpenAI 兼容网关与运行时
native/qwen4-sm89.patch           原生引擎源码补丁
native/build-info.json            上游提交、补丁与源码树固定信息
deploy/linux/                     Linux 源码准备、构建、systemd 参考脚本
deploy/windows/                   Windows 源码准备、构建脚本
deploy/*.ps1 / deploy/Verify-Production.py  Windows 服务与验收参考脚本
setup_tools/fetch_lowbit.py       官方权重与辅助资产下载器
community-builds/                 社区编译产物支持列表与提交模板
```

## License

本仓库代码采用 [Apache License 2.0](LICENSE)。PolyStrata 上游代码遵循 [MIT License](native/PolyStrata-LICENSE)。模型权重与第三方资产遵循各自上游许可，本项目不再分发权重文件。
