# 跨协议 Agent 工具流与流关闭恢复验收

[返回总览](architecture/README.md) · [接口契约](architecture/CONTRACTS.md) · [验收计划](architecture/ACCEPTANCE.md)

`verification.provider.agent_turns` 是本地推理 API 提供方的真实接口验收切片，只通过公开官方 SDK 驱动本地回环服务。它补充现有 `live.py`、`prefix.py` 与 `verification/provider/test_*.py` 未覆盖的两类验收：

1. **跨协议长程工具流**：用官方 SDK 读取流式响应，跨分片拼接完整工具参数，做严格 JSON、Schema、类型与调用 ID 校验；把助手调用与工具结果按原调用 ID 精确回填历史，再取得正常最终回答。
2. **客户端关闭流连接后的资源恢复**：读取长输出的首个可见增量后直接关闭流式连接，等待同一模型实例空闲（`LocalModel.pending == 0`），再在同一实例上发普通请求并校验答案；对具有可寻址资源的协议额外校验取消状态与清理。

本切片不测推理速度，不替代 `live.py` / `prefix.py` 的模型能力与缓存测量，也不把离线 Scripted 测试当作真实 Windows 推理成绩。

## 1. 用例矩阵

协议与用例在 `build_drivers()` 中固定顺序执行，每例输出一行 JSONL：

| 协议 | 用例 `tool_flow.*` | 用例 `stream_close_recovery.*` | 用例 `cancel_state.*` |
| --- | --- | --- | --- |
| `openai_chat`（OpenAI Chat Completions） | 流式读取 `delta.tool_calls`，拼接参数，回填 tool 消息 | 关闭流后等空闲并探测同实例 | `not_applicable`（无寻址资源） |
| `openai_responses`（OpenAI Responses） | 读取 `function_call_arguments.delta`，以 `previous_response_id` + `function_call_output` 回填 | 非 background 流关闭后等空闲并探测 | 关闭后读取 `cancelled` 并删除/确认 404 |
| `anthropic_messages`（Anthropic Messages） | 流式读取 `input_json_delta`，回填 `tool_use` + `tool_result` | 关闭流后等空闲并探测 | `not_applicable`（无寻址资源） |
| `gemini_generate_content`（Gemini GenerateContent） | 流式收集完整 `functionCall` 参数，回填 `functionCall` + `functionResponse` | 关闭流后等空闲并探测 | `not_applicable`（无寻址资源） |
| `gemini_interactions`（Gemini Interactions） | 读取 `step.delta` 的 `arguments_delta`，回填 `function_result` | 关闭流后等空闲并探测 | 关闭后读取 `cancelled` 并删除/确认 404 |

补充说明：

- `openai_chat`、`openai_responses`、`anthropic_messages`、`gemini_interactions` 要求工具 JSON 参数至少跨 2 个流分片（`fragments >= 2`）后完整拼接。`gemini_generate_content` 的官方流式响应按协议给出完整 `FunctionCall` 参数对象，没有参数增量事件，证据标记 `arguments_mode: "complete_function_call"`，不伪造分片。
- `not_applicable` 只用于协议本身没有对应能力的情况（如无寻址取消资源），或已安装的 `google-genai` SDK 不暴露 Interactions API；不会被算作通过或失败。服务端/协议错误一律记为 `failed`。

## 2. 严格判定口径

所有协议共享同一合成场景（见 `domain/scenario.py`），不依赖用户数据：

- 工具 `record_note` 的参数为 `{"code": "007", "count": 2, "payload": "<143 字符 ASCII 负载>"}`，序列化后超过 128 字符分片边界。
- 工具结果 `{"status":"ok","verification_code":"K7-419"}`；最终回答必须包含 `K7-419`。查询代码在提示词之外只存在于工具结果里，后续回答命中说明历史回填生效。

`tool_flow` 通过条件（任一不满足即 `failed`）：

1. 通过官方 SDK 的流式接口读取完整流，不绕过 SDK 直接读原始 SSE。
2. **严格 JSON**：独立解析器拒绝重复键、`NaN`/`Infinity` 和尾随内容；仅接受对象；用 JSON Schema 校验；再做**类型敏感**的精确值比较（`2.0`、`true`、数字 `7` 均不能冒充 `2`、`"007"`）。
3. **调用 ID**：必须是 `call_` 加 24 位小写十六进制（`^call_[0-9a-f]{24}$`），同一轮流内唯一，并在流事件、完成项/最终消息中保持一致。四种带参数增量的协议还检查各分片与完成项参数一致。
4. **历史精确回填**：使用流中得到的原始参数与调用 ID 构造助手工具调用；工具结果引用同一调用 ID，且只出现一次；协议要求的 system/instructions/tools 在后续请求中保持。
5. **后续正常回答**：结束原因正常（Chat `stop`、Responses `completed`、Anthropic `end_turn`、GenerateContent `STOP`、Interactions `completed`），没有再次请求工具，最终文本包含 `K7-419`。

`stream_close_recovery` 通过条件：

1. 发起长输出流式请求（要求输出 1–400 的整数）。
2. 读到首个非空可见增量后在客户端关闭流式连接，不读取终态。
3. 在 `--idle-timeout`（默认 30 秒）内 `local.pending == 0`；超时明确记为 `failed`，不等待无上限。
4. 在同一个服务实例、同一个模型对象上发起普通请求 "Compute 6 times 7. Reply with just the two digits."，回答必须包含 `42`。

`cancel_state` 仅对 OpenAI Responses 与 Gemini Interactions 适用：关闭长输出流后，轮询到资源状态为 `cancelled`，调用删除并确认再次读取为 404；其余三种协议直接输出带原因的 `not_applicable`。

## 3. 输出与隔离

- **本地启动**：复用唯一组装根 `windows/launch/composition.py:Application`。`composition.py` 按需加载 `.work\upstream\polystrata`（或 `Application` 默认路径）、`executor(plan, label)`、`bind(engine, {"acceptance": 临时密钥}, plan=plan)`，用 `windows.launch.serve.listen` 在 `127.0.0.1` 的临时端口（端口 `0`）启动 OpenAI / Anthropic / Gemini 三个入口。
- **临时密钥**：每次运行用 `secrets.token_urlsafe(32)` 生成一次性本地 API 密钥，只存在于进程内；不写入报告、不打印；异常理由中的密钥会被替换为 `[redacted]`。官方 SDK 客户端均禁用环境代理发现（`trust_env=False`）。
- **报告**：写入 `reports\<name>.jsonl`（`--name` 默认 `agent-turns-<时间>`），以独占模式 `x` 创建，已存在同名文件会失败而不是覆盖。每例一行 JSON，同时打印到 stdout；stderr 最后输出一行汇总与报告路径。文件仅含用例行，不含密钥或生成的原始文本。
- **不把伪测试算真实成绩**：`verification/provider/agent_turns/tests/` 下的离线测试使用 `verification/provider/conftest.py` 的 `Scripted` 引擎与 `Images`，只验证测试自身逻辑与协议驱动；离线测试不会写入真实成绩，也不代替 Windows 实机验收。

单行 JSONL 结构：

```json
{"case":"tool_flow.openai_chat","protocol":"openai_chat","kind":"tool_flow","status":"passed","passed":true,"turns":2,"duration_ms":1234,"reason":null,"evidence":{"call_id":"call_0123456789abcdef01234567","fragments":2,"stream_chunks":6,"final_answer_ok":true}}
```

字段：

| 字段 | 含义 |
| --- | --- |
| `case` | `<kind>.<protocol>` |
| `protocol` | 上表五种协议名之一 |
| `kind` | `tool_flow` / `stream_close_recovery` / `cancel_state` |
| `status` | `passed` / `failed` / `not_applicable` |
| `passed` | `true` / `false`；`not_applicable` 时为 `null` |
| `turns` | 实际完成的请求轮数；`not_applicable` 为 0 |
| `duration_ms` | 该例墙钟耗时 |
| `reason` | 失败或不适用的可读原因；通过为 `null` |
| `evidence` | 协议证据：分片数、调用 ID、事件数、`idle_ok`、`idle_ms`、`probe_ok`、`cancel_status`、`cleanup_ok` 等 |

退出码：没有任何 `failed` 且至少有一例 `passed` 时为 `0`，否则为 `1`（全为 `not_applicable` 也返回 `1`）。

## 4. 在 Windows 实机运行

前置条件（D 盘工作区，例如 `D:\MoE-Turbo`）：

- 项目根目录下有 `.venv`（已同步 `uv.lock` 依赖）。
- `.work\upstream\polystrata` 已由安装器准备（包含 `terminal\serve\server.py`）。
- `.runtime\model` 已具备经校验的模型与视觉/编码资产、`.runtime\plan.json`；权重与引擎已按计划安装（`build\native\strata-poly.exe` 或计划指定的后端引擎）。
- `verification\evidence\rtx4070-laptop\service-fp16.json` 为服务计划覆盖 JSON，字段与 `windows.launch --plan` / `.runtime\plan.json` 相同（例如 `backend`、`context`、`concurrency`、`draft`、`kv` 等）。提供 `--plan` 时按 `Application.recommended` + `configure` 计算最终计划；省略 `--plan` 时使用 `Application.installed_plan({})` 读取 `.runtime\plan.json`。计划路径相对项目根解析。
- 验收命令会启动独立的模型实例。8 GB 测试机先停止服务以免同一块显卡同时承载两个实例。

从项目根目录（PowerShell 或 cmd）执行：

```powershell
# 使用项目虚拟环境解释器（推荐）
.venv\Scripts\python.exe -m verification.provider.agent_turns --plan verification\evidence\rtx4070-laptop\service-fp16.json --name agent-turns-20261226

# 若已激活 .venv 或 PATH 中 python 就是该环境
python -m verification.provider.agent_turns --plan verification\evidence\rtx4070-laptop\service-fp16.json --name agent-turns-20261226
```

查看退出码与报告：

```powershell
$LASTEXITCODE
Get-Content reports\agent-turns-20261226.jsonl
```

可选参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--plan PATH` | 无 | 服务计划覆盖 JSON；相对路径按项目根解析 |
| `--name NAME` | `agent-turns-<时间>` | 报告名，只允许字母、数字、`_`、`-`；写入 `reports\<name>.jsonl` |
| `--root PATH` | 当前目录 | 项目根目录 |
| `--exe PATH` | 自动选择 | 显式指定引擎可执行文件 |
| `--timeout SEC` | `240` | 每个 SDK 请求的读取超时 |
| `--idle-timeout SEC` | `30` | 关闭流后等待模型空闲的上限 |

Windows 目标机在五种 API 入口上共得到 12 项通过、0 项失败、3 项不适用。详见[逐例结果](../verification/evidence/rtx4070-laptop/agent-live-01.jsonl)和[测试条件](RESULTS.md#api工具和前缀)。

## 5. 离线自检

离线测试使用 Scripted 引擎与真实 FastAPI/回环端口/SDK 客户端，不加载真实权重与引擎：

```powershell
.venv\Scripts\python.exe -m ruff check verification\provider\agent_turns
.venv\Scripts\python.exe -m ruff format --check verification\provider\agent_turns
.venv\Scripts\python.exe -m pytest verification\provider\agent_turns
```

在 macOS/Linux 的当前工作区：

```bash
.venv/bin/python -m ruff check verification/provider/agent_turns
.venv/bin/python -m ruff format --check verification/provider/agent_turns
.venv/bin/python -m pytest verification/provider/agent_turns
```

离线测试覆盖：严格 JSON/Schema/类型/调用 ID 规则、`not_applicable` 与 `failed` 分类和退出码、独占 JSONL 且不泄露密钥、计划文件解析、五种协议的真实 SDK 流式工具流与历史回填（含参数值错误时严格失败）、五种协议关闭流后的空闲等待与同实例探测、可寻址协议的取消状态/清理，以及 `run_live` 端到端回环报告写入。
