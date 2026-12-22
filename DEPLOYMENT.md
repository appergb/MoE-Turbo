# Qwen4-35B-A3B 线上生产环境部署与运维全流程手册（OpenAI Responses API）

本文档整理了将 **Qwen4-8G-Turbo（`Qwen4-35B-A3B`, `heretic-v3`, `Q4_K_Pure`）** 部署到 **Windows RTX 4070 (8GB VRAM + 32GB DDR5)** 并作为标准线上 **OpenAI Responses API (`/v1/responses`)** 对外提供 7×24 小时生产服务的完整标准作业流程（SOP）。

## 一、生产架构总览

1. **公网接入层（TLS + WAF + 零缓冲流式转发）**
   - **无固定公网 IP 场景（家庭/办公宽带，首选推荐）**：使用 **Cloudflare Tunnel (`cloudflared`)** 建立出站加密隧道，将你的公网域名 `<YOUR_API_DOMAIN>` 直连本机 `127.0.0.1:8051`，免路由器端口映射、自带 TLS 证书与 DDoS 防护。
   - **有公网 IP / 云主机 FRP 反代场景**：使用 **Caddy (`deploy/Caddyfile`)** 或 **Nginx (`deploy/nginx-responses.conf`)** 终止 HTTPS 443，强制关闭代理缓冲（`flush_interval -1` / `proxy_buffering off`）实现零延迟 SSE 流式吐字。
2. **API 网关与多租户安全层（`serve.py`）**
   - OpenAI Responses、Chat Completions、文本 Completions、Anthropic Messages 和 Gemini 内容生成共用一个推理引擎。
   - 所有协议都支持 Bearer 鉴权。每个 API Key 拥有独立密码学租户空间，跨租户的 `response_id`、`conv_id`、`file_id` 与 KV 缓存严格隔离。
   - 内置 `--max-queue 64` 反压保护（满载立即返回 `HTTP 429` + `Retry-After: 1`）、`X-Request-Id` 全链路追踪、`/health` 存活探针与 `/v1/ready` 就绪探针。
3. **进程守护与操作系统加固层（`deploy/Install-WindowsProduction.ps1`）**
   - 自动禁用 Windows 接电休眠、睡眠与网卡省电断连，保障笔记本/工作站全天候在线。
   - 注册 `Qwen4ResponsesAPI` 开机自启后台服务（优先使用 NSSM，无 NSSM 时自动注册 `SYSTEM` 级开机计划任务 + `Watchdog-Server.ps1` 3 秒崩溃自愈与 64 MiB 日志轮转）。

## 二、标准上线流程（4 步投产）

### 第 1 步：唤醒并准备 Windows RTX 4070 节点（首次仅需执行一次）

在 Windows RTX 4070 上接通电源、连接局域网，以**管理员身份**打开 PowerShell 执行以下命令（开启 OpenSSH、放行局域网 SSH 22 端口、关闭接电休眠并查看当前 IP）：

```powershell
# 1. 关闭接电睡眠与休眠，防止机器待机掉线
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0

# 2. 启动 OpenSSH Server 并放行局域网 22 端口（供 Mac 远程一键推送）
Start-Service sshd
Set-Service sshd -StartupType Automatic
New-NetFirewallRule -Name "Qwen4-OpenSSH-LAN" -DisplayName "Qwen4 OpenSSH LAN" `
    -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22 `
    -Profile Private,Domain -ErrorAction SilentlyContinue

# 3. 确认当前局域网 IPv4 地址（例如 <WINDOWS_IP>）
ipconfig
```

> **32GB 内存机型必查项**：为跑满 `1,048,576`（1M）无损 `q8_0` KV 上下文（需约 `10.29 GiB` WDDM `HOST_NUMA` 映射池），请确保 Windows 虚拟内存页面文件（Pagefile）设置为 **≥ 32768 MB**。

### 第 2 步：从 MacBook 一键远程部署到 Windows RTX 4070

在仓库根目录运行自动化推送脚本（会自动定位 Windows 上的 `qwen4-sm89.exe` 所在目录、备份旧代码、清理 20 个旧版冗余脚本、保留已有 `config\context.txt` 与 `config\api_keys.txt`、注册 `Qwen4ResponsesAPI` 守护服务并跑完 8 项上线验收自检）：

```bash
cd <repo-root>
./deploy/push_to_windows.sh --host <USER>@<WINDOWS_IP>
```

- 如果 DHCP 分配了新 IP，将 `--host` 替换为 `<USER>@<新IP>`；若需显式指定 Windows 安装路径，追加 `--install-dir "D:\Qwen4\Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64"`。
- 若希望局域网内设备也直接通过 `<WINDOWS_IP>:8051` 访问（同时保留 Bearer Key 鉴权），可追加 `--open-lan-port`。
- 默认不传 `--context`，使每次服务重启都自动读取 `config\context.txt`。
- 如果不通过 Mac SSH、而是直接在 Windows 本机操作，将仓库文件覆盖至模型目录后，在管理员 PowerShell 运行：
  ```powershell
  .\deploy\Install-WindowsProduction.ps1
  ```

### 第 3 步：绑定公网域名与 HTTPS 加密网关（对外提供线上服务）

推理引擎按 `config.md` 绑定 `0.0.0.0:8051`（Windows 防火墙默认不放行该端口，仅本机及反向代理可达），通过以下任一方案安全暴露公网 HTTPS 接口：

#### 方案 A：Cloudflare Tunnel（无公网 IP 首选，一条命令开通公网 HTTPS）
1. 在 Cloudflare Zero Trust 控制台创建一个 Tunnel，将 Public Hostname `<YOUR_API_DOMAIN>` 的上游指向本机 `8051` 端口，复制生成的 `TunnelToken`。
2. 在 Windows RTX 4070 管理员 PowerShell 中运行：
   ```powershell
   .\deploy\Install-PublicGateway.ps1 -Mode CloudflareTunnel -Domain <YOUR_API_DOMAIN> -TunnelToken "<粘贴你的_TUNNEL_TOKEN>"
   ```
   （若使用本地凭证文件模式，按 `deploy\cloudflared-config.yml` 模板填写 UUID 后执行 `cloudflared service install` 即可。）

#### 方案 B：Caddy / Nginx（有公网 IP 或云服务器 FRP 转发）
- **Windows 本机 Caddy 自动签发证书**：
  ```powershell
  .\deploy\Install-PublicGateway.ps1 -Mode Caddy -Domain <YOUR_API_DOMAIN>
  ```
- **Linux 云服务器 Nginx 反代**：直接使用 `deploy/nginx-responses.conf`（已配好 `client_max_body_size 128m;`、`proxy_buffering off;` 与 `proxy_read_timeout 3600s;`）。

### 第 4 步：多租户 API Key 签发、轮换与全链路线上验收

#### 1. 签发、查看与吊销租户 API Key（Windows PowerShell）
```powershell
# 为新业务方/客户签发独立隔离的 Bearer Key 并热重载服务
.\deploy\Manage-ApiKeys.ps1 -Action add -Tenant "client_alpha" -ReloadService

# 查看当前已签发的所有租户 Key（脱敏展示）
.\deploy\Manage-ApiKeys.ps1 -Action list

# 吊销指定租户或前缀的 Key 并立即生效
.\deploy\Manage-ApiKeys.ps1 -Action revoke -Match "client_alpha" -ReloadService
```

#### 2. 从任意外部机器执行 8 项生产验收测试
```bash
python3 deploy/Verify-Production.py \
  --base-url https://<YOUR_API_DOMAIN> \
  --api-key <YOUR_API_KEY>
```
脚本将依次核验：`/health` 与 `/v1/ready` 探针、无 Key 请求 `401` 拦截、Chat、Messages 和 Gemini 的生成结果与结束状态、流式 SSE 深度思考 + 摘要、受限函数工具调用（`allowed_tools`）、`/v1/conversations` 有状态会话生命周期、认证 `/v1/metrics` 指标接口以及只读监控面板 `/dashboard`。

## 三、外部客户端标准接入示例（OpenAI 官方 SDK / Codex CLI / Agents SDK）

### 协议与流式错误处理

模型名为 `Qwen4-35B-A3B`。所有端点都接受 Bearer 鉴权。每次请求只选一种鉴权方式，密钥放请求头。用 `GET /v1/capabilities` 查询能力。

| 接口 | POST 路径 | 使用范围 |
| --- | --- | --- |
| OpenAI Responses | `/v1/responses` | 支持历史续接、会话、后台任务、结构化输出和函数调用 |
| OpenAI Chat | `/v1/chat/completions` | 支持 messages、函数工具与回传、response_format、stream_options.include_usage |
| OpenAI Completions | `/v1/completions` | 单条文本 prompt，按用户消息送入聊天模板 |
| Anthropic Messages | `/v1/messages`、`/v1/messages/count_tokens` | 支持 x-api-key、system、图文、tool_use 与 tool_result。thinking 控制本地思考开关，不生成签名思考块 |
| Gemini | `/v1beta/models/Qwen4-35B-A3B:generateContent`、`:streamGenerateContent?alt=sse` | 支持 x-goog-api-key、contents、inlineData 图片、函数声明和结果 |

OpenAI 可用 `/openai/v1` 前缀，Anthropic 可用 `/anthropic/v1`。兼容端点每轮带完整历史，不创建可查询的 Responses 资源。仅支持单候选生成，不支持托管工具和自定义停止串。

普通文本请求从首个输出事件开始发送 SSE。带工具的前台请求默认只缓冲开头的少量事件，长回答会实时发送。工具参数始终要等完整校验后才能交给客户端。JSON 约束请求默认等校验完成后再发送。客户端和反代的首包超时应覆盖排队与生成时间。通过 `X-Qwen-Stream-Mode` 选择 `auto`（默认）、`live`（实时输出，工具参数仍须先通过校验）或 `validated`（前台请求统一等校验）。后台任务按原有方式先入队。

- 首包前的模型校验失败返回 HTTP 502。查看 `error.code`，例如 `invalid_tool_call`、`incomplete_reasoning`、`tool_schema_mismatch`。过载或引擎不可用时按 429 / 503 的 `Retry-After` 退避。
- 首包发出后 HTTP 状态固定。Responses 仅以 `response.completed` 作为成功，`response.failed` 的 `response.error.detail_code` 提供细分原因，`response.incomplete` 表示未完成。Chat 需检查错误、finish_reason 和 `[DONE]`，Messages 需检查错误、stop_reason 和 `message_stop`，Gemini 需检查错误与 finishReason。断流缺少终止事件时不要执行工具或盲目重放有副作用的操作。
- 通过响应头 `X-Request-Id` 关联服务日志中的协议、错误码和流启动状态。监控面板的窗口、悬浮提示和会话均速使用引擎实际处理时长，并发区间合并计时。窗口跨度和开机时长仍表示自然时间。

### 接口源码与引擎边界

Chat 和 Messages 的消息转换、流事件、非流式收集，以及 Responses 的工具声明和调用事件，复用 PolyStrata 的服务端实现。模型输出使用上游 OutputParser 恢复可识别的工具格式，调用必须有完整的控制标记并匹配声明。Responses 的会话、后台任务、租户隔离、Gemini 适配和监控由本项目维护。自定义工具使用字符串 input，grammar 作为模型提示，不保证语法约束解码。

`qwen_local/polystrata.py` 随仓库分发，离线运行无需另装 PolyStrata。更新时先按附录 A 准备源码，再使用 `python3 tools/sync_polystrata.py "$src"` 从固定提交提取。加 `--check` 可验证一致性。请保留 [上游 MIT 许可](native/PolyStrata-LICENSE)。

### 1. OpenAI Python SDK 标准调用（流式思考 + 结构化输出 / 工具调用）

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://<YOUR_API_DOMAIN>/v1",
    api_key="<YOUR_API_KEY>",
)

with client.responses.stream(
    model="Qwen4-35B-A3B",
    instructions="你是一名严谨的系统架构师。",
    input="设计一套高并发限流器，并给出关键边界条件。",
    reasoning={"effort": "xhigh", "summary": "concise"},
) as stream:
    for event in stream:
        if event.type == "response.output_text.delta":
            print(event.delta, end="", flush=True)
        elif event.type in ("response.failed", "response.incomplete"):
            raise RuntimeError(event.type)
    if stream.get_final_response().status != "completed":
        raise RuntimeError("Incomplete response")
```

### 2. 无状态明文思维链回放（`store=False` 模式）

```python
r1 = client.responses.create(
    model="Qwen4-35B-A3B",
    input="分析 Rust 异步运行时 work-stealing 队列的 ABA 问题。",
    store=False,
    reasoning={"effort": "xhigh"},
)

r2 = client.responses.create(
    model="Qwen4-35B-A3B",
    input=[*r1.output, {"role": "user", "content": "基于刚才的推导给出 epoch-based 解决方案。"}],
    store=False,
    reasoning={"effort": "xhigh"},
)
print(r2.output_text)
```

## 四、动态上下文配置（`config/context.txt`）

上下文长度现已独立存放于 `config/context.txt`（默认 `262144`，即 256K）。你可以随时用记事本或任意编辑器修改该文件，**重启服务后自动读取并应用**，无需重新修改启动脚本、NSSM 服务或计划任务参数。

- **支持格式**：整数（`8192` ~ `1048576`）、`0`（等价于 `1048576` / 1M），或简写（`64k` / `128k` / `256k` / `512k` / `1m`），支持 `#` 注释与 UTF-8 BOM。
- **优先级**：显式命令行 `--context` > `config/context.txt` > 环境变量 `QWEN_CONTEXT` > 内置默认 `262144`。
- **升级保护**：运行 `deploy/push_to_windows.sh` 或 `deploy/Install-WindowsProduction.ps1` 时，若目标机已存在 `config/context.txt`，会自动保留你当前的修改。
- **生效方式**：修改后重启服务，查看 `runtime/server.log` 首行 `listening {... 'context': <数值>, 'context_source': '...config/context.txt'}` 即可确认生效。

## 五、日常生产运维速查表

| 运维场景 | 执行命令（Windows PowerShell） |
| :--- | :--- |
| 调整上下文长度并生效 | 编辑 `.\config\context.txt`（如改为 `131072` 或 `1m`），然后重启服务 |
| 查看实时推理日志与吞吐指标 | `Get-Content .\runtime\server.log -Tail 50 -Wait` |
| 查询引擎健康态与 KV 缓存计数 | `.\python\python.exe local.py status` |
| 检查负载均衡就绪态（免 Key） | `Invoke-WebRequest -UseBasicParsing http://localhost:8051/v1/ready` |
| 重启生产守护服务（NSSM 模式） | `Restart-Service Qwen4ResponsesAPI` |
| 触发守护进程热拉起（Watchdog 模式） | `.\deploy\Manage-ApiKeys.ps1 -Action list -ReloadService` |
| 停止后台守护进程进行停机维护 | `Set-Content .\runtime\watchdog.stop "1"; Stop-ScheduledTask -TaskName Qwen4ResponsesAPI` |

---

<a id="linux-native-build"></a>

## 附录 A：Ubuntu / Linux 部署（CUDA SM89，已在 RTX 4070 Laptop 上实测）

同一套 Responses API 网关可直接运行在 Linux 上，无需 Windows 专用组件：

1. **从干净源码构建引擎**。在 Turbo 仓库根目录执行以下命令。需要 Git、Python 3、CUDA 12.x 开发工具包、CMake ≥ 3.24、Ninja 和 GCC/G++ 13。

   ```bash
   src="$(mktemp -d)/PolyStrata"
   deploy/linux/prepare-source.sh "$src"
   QWEN_CUDA_ARCH=89 QWEN_BUILD_JOBS=3 deploy/linux/build-engine.sh "$src"
   ```

   准备脚本只创建新目录，按 `native/build-info.json` 固定的提交下载上游，验证补丁 SHA-256、应用结果和完整源码树。旧版已打补丁的目录请保留，另选新目录重新生成。无需手动复制头文件或删除计时调用。

   上例针对 SM89。其他 GPU 可省略 `QWEN_CUDA_ARCH` 自动检测。构建将写入当前仓库的 `lowbit/poly/qwen4-sm89`、`lowbit/poly/strata-vision` 和 `native/build-info-linux*.json`。仅验证编译时可传第二个参数指定隔离输出目录，并用 `QWEN_BUILD_DIR` 指定新的构建目录。

   预填充分阶段计时默认关闭。诊断时给引擎进程设置 `STRATA_POLY_PREFILL_PROFILE=1`，从标准错误读取 `PREFILL_PROFILE`。计时会同步 CUDA 流，测完请关闭。与上游相关的许可说明见 [PolyStrata MIT License](native/PolyStrata-LICENSE)。

2. **准备权重**：与 Windows 相同的 `lowbit/` 目录（`Heretic-v3-Q4_K_Pure`、`Qwen4-35B-A3B-ngram-Q8_0.gguf`、`mmproj-BF16.gguf`、`poly/ple-cache-q8.bin`、`poly/draft_vocab.bin`、`poly/profiles`、`df2/`）。权重文件 Windows / Linux 通用，不需要重新量化。
3. **Python 依赖**：`python3 -m venv venv && venv/bin/pip install jsonschema olefile striprtf xlrd cryptography python-multipart defusedxml pypdfium2 av pillow tiktoken regex psutil numpy`。
4. **安装服务**：`sudo deploy/linux/install-service.sh <repo> <venv/bin/python>` —— 注册 `qwen4-responses.service`（开机自启、崩溃自动拉起）与 `qwen4-tune.service`（CPU 性能调度器 + NVIDIA 持久模式），并把系统默认目标切到 `multi-user.target`（无桌面，独显 VRAM 占用从约 490 MiB 降到约 18 MiB）。恢复桌面：`sudo systemctl set-default graphical.target`。
5. **Linux 下与 Windows 不同的默认值**：
   - `--vram-reserve-mib` 默认 `192`（Windows WDDM 为 448），可用环境变量 `QWEN_VRAM_RESERVE_MIB` 覆盖；释放的显存全部分给热专家。
   - 没有 WDDM 的 ~50% 固定内存上限：全部 7,610 个冷专家都在固定内存（pinned）镜像中。
   - 上下文长度同样读取 `config/context.txt`，API Key 同样读取 `config/api_keys.txt`。
