# MoE-Turbo 源码调用 API

`moe_turbo` 提供轻量的 MLX 风格 Python 源码调用入口：通过本地执行器加载 Qwen4 Heretic-v3，复用服务的生成用例（`LocalModel` / `Formats`），不创建 HTTP 监听、不需要凭据、不调用任何 SDK 或远端服务。默认读取仓库根目录下的 `.runtime/model`，由唯一组装根 `windows/launch/composition.py` 装配执行器、编码器、媒体投影和格式化器。

## 1. 快速开始

在 Windows 项目根目录运行 `.\MoE-Turbo.cmd setup` 准备引擎和模型。8 GB 显卡上先运行 `.\MoE-Turbo.cmd stop` 释放服务占用的显存，再用 `.\.venv\Scripts\python.exe` 运行下面的代码。

```python
from moe_turbo import load

with load() as moe:
    reply = moe.generate("用一句话解释 MoE。")
    print(reply.text)
    print(reply.stats.output_tokens)
```

流式输出：

```python
from contextlib import closing

from moe_turbo import load

with load() as moe:
    with closing(moe.stream("写一首关于秋天的五言绝句。")) as stream:
        for chunk in stream:
            if chunk.kind == "text":
                print(chunk.text, end="", flush=True)
            elif chunk.kind == "done":
                reply = chunk.reply
        print(f"\n[{reply.finish}, {reply.stats.output_tokens} tokens]")
```

> 默认 `effort="high"`，模型先思考再回答。思考和正文分别以 `reasoning` 与 `text` 块给出；若只想输出正文，可传 `effort="off"`（见第 3 节）。

## 2. 加载与定制

### 只改上下文或并发数

用整数指定窗口大小。模型的 1M 上限是 **1,048,576 个位置**，输入、媒体占位和输出共用这些位置。只改上下文时，加载器会根据本机硬件、最终并发数、后端和引擎路径重新计算运行参数。

```python
from moe_turbo import load

with load(context=1_048_576) as moe:
    print(moe.capacity, moe.plan.backend, moe.plan.kv)
    print(moe.plan.concurrency, moe.plan.kv_blocks, moe.plan.kv_warm_mib)
```

`load(context=65_536)` 与 `load(plan={"context": 65_536})` 等价。需要单序列时可以显式传 `concurrency=1`。未设置这两个参数时，加载器沿用本机文件中的值。文件也未指定时，默认窗口为 32,768，并发数为 1。

在可用主存不足以存放完整 KV 镜像时，原生 PolyStrata 单序列计划可自动启用磁盘分层。多并发和外部自定义引擎不会自动启用这项功能。1M 代表可请求的位置上限，实际能否加载取决于本机资源。生成前可以检查 `moe.capacity` 和 `moe.plan`。

### 覆盖本机设置

```python
from moe_turbo import load

with load(context=65_536, concurrency=1, plan={"draft": "off", "threads": 8}) as moe:
    print(moe.capacity, moe.plan)
```

设置的优先级从高到低为 `context` 和 `concurrency` 关键字、`plan` 映射、所选安装目录的 `.runtime/plan.json`、硬件推荐。加载器只读本机文件，也不会修改传入的字典。推荐值按最终窗口、并发数和后端计算。请在本机文件中只保留要固定的参数，完整计划中的显式缓存布局会覆盖自动选择。

更改运行方式时，加载器会停用旧配置中已不适用的选项。同一次调用中明确指定的互斥选项仍会报错。

- `load(context=32_768)` 从 1M 切回普通窗口时，若新布局不再分层，旧的磁盘缓存和预取设置会停用。KV 精度保持不变。
- `load(plan={"draft": "off"})` 会停用旧的草稿筛选、量化和动态词表。`load(plan={"resident": 128})` 固定驻留专家数，同时停用旧的专家交换、热度衰减和专家跟踪设置。
- 显式切换到 llama.cpp 时，线程和批量等通用选项会保留，PolyStrata 专用的草稿、专家跟踪和缓存布局不再生效。llama.cpp 只支持单序列和 FP16 或 Q8_0 KV。若本机保存了 `k8v4`，请明确选择支持的精度，例如 `load(plan={"backend": "llama-cpu", "kv": "fp16"}, concurrency=1)`。

如果要完全控制运行参数，可传 `load(plan=Plan(context=65_536, draft="off"))`，其中 `Plan` 由 `from moe_turbo import Plan` 导入。该形式直接使用传入对象，跳过硬件探测和本机计划文件，不能再单独传 `context` 或 `concurrency`。希望保留自动推荐时请用字典。

### 使用外部安装目录或自定义引擎

修改 Python 推理逻辑后请重启 Python 进程，再导入修改后的模块。修改项目自带算子时，先停止服务并运行 `.\MoE-Turbo.cmd rebuild`。如果已经在工作目录中准备好独立引擎，可以指定适配层源码和可执行文件。

```python
from pathlib import Path
from moe_turbo import load

root = Path(r"D:\MoE-Turbo")
with load(
    root=root,
    source=root / ".work/upstream/polystrata",
    executable=root / "build/native/strata-poly.exe",
    label="experiment",
) as moe:
    print(moe.generate("解释 KV 缓存的作用。", max_tokens=256).text)
```

`root` 决定模型和配置来自哪套安装。加载时不会下载缺失的权重、编码器或视觉资产。CPU 后端也需要已准备好的 PolyStrata Python 适配层和视觉程序。它不会更改当前 Python 导入的 `moe_turbo` 源码。显式传入的 `source` 和 `executable` 相对路径都从当前工作目录解析。若要换用另一棵 PolyStrata 源码树，先关闭实例并重新启动 Python 进程，以免已导入的 `serve.server` 遮蔽指定目录。

`load(*, plan=None, context=None, concurrency=None, root=None, source=None, executable=None, label="native") -> Model`

| 参数 | 含义 |
| --- | --- |
| `plan` | `None` 采用自动推荐和本机设置。映射仅覆盖指定字段。完整 `Plan` 原样使用。 |
| `context` | 1 至 1,048,576 之间的整数，含输入和输出。 |
| `concurrency` | 1 至 16 之间的整数。llama.cpp 后端要求为 1。 |
| `root` | 仓库根目录，默认是本包所在仓库；决定 `.runtime/model`、`.work/` 与默认引擎路径。 |
| `source` | 上游 PolyStrata 源码树路径，用于从修改后的源码启动 `serve.server` 适配层；未指定时沿用 `Application` 默认值。 |
| `executable` | 指定引擎可执行文件；未指定时由 `Application` 选择 `build/native/strata-poly.exe` 或 `build/upstream/strata-poly.exe`。 |
| `label` | 引擎日志名，写入 `.work/logs/<label>.log`，只允许字母、数字、`_`、`-`，默认 `native`。 |

返回的 `Model` 暴露 `id`、`plan`、`capacity`（实际可用上下文位置数）、`runtime`（底层 `LocalModel`，可访问 `codec` 等）和 `closed`。

`load()` 只做参数校验与组装调用；真正的引擎启动、权重校验与执行器构造在 `windows/launch/composition.py` 内完成（见第 10 节）。

## 3. 单轮推理

```python
reply = moe.generate("你好")
reply = moe.generate(
    [{"role": "system", "content": "简洁回答。"}, {"role": "user", "content": "你好"}],
    max_tokens=128,
    temperature=0.2,
    effort="low",
)
```

`messages` 可以是字符串（等价于单条 `user` 消息），也可以是 OpenAI 兼容的消息序列：`system` / `developer` / `user` / `assistant` / `tool` 角色；`content` 可为字符串或内容块列表（`text`、`image`、`image_url`、`video`、`video_url`）；助手消息可带 `reasoning_content` 与 `tool_calls`；工具消息带 `tool_call_id`。

`generate()` 返回 `Reply`：

| 字段 | 含义 |
| --- | --- |
| `text` | 正文（已应用停止序列过滤）。`str(reply)` 等价于 `reply.text`。 |
| `reasoning` | 思考文本（`effort="off"` 时为空）。 |
| `tool_calls` | `tuple[Action, ...]`；`Action(name, arguments, id)`，`arguments` 已按声明的 JSON Schema 校验并转换为字典/数字等类型。 |
| `finish` | 引擎结束原因，通常为 `"stop"` 或 `"length"`。 |
| `stop_sequence` | 命中的停止序列，未命中为 `None`。 |
| `stats` | `Completion`：`prompt_tokens`、`output_tokens`、`reused`、`read`、`prefill_ms`、`decode_ms`、投机接受与专家计数等。 |
| `reasoning_tokens` | 思考阶段生成的词元数。 |
| `message()` | 转为可追加到历史的标准助手消息字典（含 `reasoning_content`、`tool_calls`）。 |

### 生成选项

`generate()` 接受与 `stream()` 相同的关键字选项：

| 选项 | 说明 |
| --- | --- |
| `tools` | 工具声明列表（见第 6 节）。 |
| `tool_choice` | `None`/`"auto"`、`"none"`、`"required"`/`"any"`，或强制调用：`{"type": "function", "name": "..."}`（也接受 OpenAI 嵌套形式）。 |
| `parallel_tools` | 默认 `True`；为 `False` 时本轮最多允许一次工具调用，多余调用触发 `InvalidAnswer`。 |
| `effort` | 思考档位：`"off"`、`"low"`、`"high"`（默认）、`"xhigh"`；同时接受 `none`/`minimal`/`medium`/`max` 等别名。 |
| `preserve_thinking` | 默认 `True`；多轮编码时保留历史助手思考。 |
| `max_tokens` | 输出上限；未指定时为 `min(8192, 剩余上下文)`。超出上下文窗口抛出 `CapacityError`，输入永不被截断。 |
| `temperature`、`top_p`、`top_k`、`min_p`、`frequency_penalty`、`presence_penalty`、`repeat_penalty`、`seed` | 采样参数，取值与校验规则与协议层一致（如 `temperature` ∈ [0,2]，`top_k`/`seed` 必须为整数）。 |
| `stop` | 一个字符串或字符串序列；命中后截断正文并在 `Reply.stop_sequence` 报告命中项。 |
| `cancel` | `threading.Event`，用于从其他线程取消本次生成（见第 8 节）。 |

选项、工具 Schema、媒体输入和上下文容量均在本轮提交给执行器之前检查。非法请求不会占用生成槽。

## 4. 流式输出

`stream(messages, **options)` 返回迭代器，依次产出 `Chunk`：

```python
for chunk in moe.stream("讲个短故事", effort="off"):
    if chunk.kind == "text":
        print(chunk.text, end="", flush=True)
    elif chunk.kind == "reasoning":
        ...
    elif chunk.kind == "tool_call":
        print(chunk.call.name, chunk.call.arguments)
    elif chunk.kind == "done":
        reply = chunk.reply   # 完整的 Reply，含统计与所有工具调用
```

- `kind == "text"`：正文增量，`chunk.text`。
- `kind == "reasoning"`：思考增量，`chunk.text`。
- `kind == "tool_call"`：一个完整解析并校验过的工具调用，`chunk.call` 为 `Action`。
- `kind == "done"`：最后一个块，`chunk.reply` 为完整 `Reply`；此后迭代结束。

收到 `done` 时，本次请求已经释放执行槽，可以立即发起下一轮。若要提前退出，使用 `with closing(moe.stream(...)) as stream` 或显式调用 `stream.close()`。仅用 `break` 跳出循环时，仍有引用的迭代器可能继续占用执行槽。

## 5. 多轮对话

### 方式一：显式消息列表

```python
messages = [{"role": "user", "content": "我的工单号是 84217。"}]
reply = moe.generate(messages, effort="off")
messages.append(reply.message())
messages.append({"role": "user", "content": "我的工单号是多少？"})
reply = moe.generate(messages, effort="off")
```

`generate`/`stream` 不会修改传入的列表；历史完全由调用方持有，便于分叉、裁剪或持久化。

### 方式二：`Chat` 会话

```python
chat = moe.chat(system="简洁回答。", effort="off")
reply = chat.send("我的工单号是 84217。")
reply = chat.send("我的工单号是多少？")
print(chat.messages)        # [system, user, assistant, user, assistant]
```

`Chat` 保持 `messages` 列表（可变），并支持：

- `chat.send(content=None, *, images=None, **options)`：`content` 为字符串或内容块列表；省略/传 `None` 时不新增用户消息，直接基于当前历史继续生成（用于工具结果之后）。
- `chat.stream(content=None, *, images=None, **options)`：流式版本；只有收到 `done` 块才提交用户与助手消息到历史，取消、提前关闭或异常都不会污染历史。
- `chat.tool_result(call, content)`：把工具输出追加为 `role="tool"` 消息；`content` 为字符串时原样保存，否则按 JSON 编码。
- 构造时通过 `tools=` 与关键字选项设置默认值（如 `effort`、`temperature`、`max_tokens`）；每次 `send`/`stream` 可覆盖。`tools=[]` 可临时关闭默认工具集。
- `Chat(model, ...)` 也可直接构造；`moe.chat(...)` 等价。

`send`/`stream` 失败或被取消时不会提交本次用户消息与助手回复；已提交的历史保持不变，可直接重试。

## 6. 工具调用

工具声明支持简写或 OpenAI 包装形式，两者等价：

```python
SCHEMA = {
    "type": "object",
    "properties": {"code": {"type": "string"}, "count": {"type": "integer"}},
    "required": ["code", "count"],
    "additionalProperties": False,
}
lookup = {"name": "lookup", "description": "查找记录", "parameters": SCHEMA}
lookup_openai = {"type": "function", "function": lookup}

reply = moe.generate(
    "查询编号 123 的 2 条记录。",
    tools=[lookup],
    tool_choice="required",
    effort="off",
)
for call in reply.tool_calls:
    print(call.name, call.arguments, call.id)   # lookup {'code': '123', 'count': 2} call_...
```

多轮工具调用（使用 `Chat`）：

```python
chat = moe.chat(system="必要时调用工具。", tools=[lookup], effort="off")
reply = chat.send("查询编号 123 的 2 条记录。")
while reply.tool_calls:
    for call in reply.tool_calls:
        result = run_my_tool(call.name, call.arguments)   # 由调用方在本地执行
        chat.tool_result(call, result)
    reply = chat.send()                                    # 继续生成
print(reply.text)
```

说明：

- 工具 Schema 在请求前由 JSON Schema 校验；名称缺失/重复或 Schema 非法会立即抛出 `ValueError`。
- 工具参数在解码时由 `parse_tool_call` 解析并按 Schema 校验；未声明函数、参数不符合 Schema、响应在工具调用中途结束或违反 `parallel_tools=False` 时抛出 `InvalidAnswer`。
- `tool_choice="none"` 会忽略本轮工具声明；指定具体工具时只保留该工具并附加调用指令。
- 模型只生成工具调用；工具本身由调用者在本地执行，结果通过 `Chat.tool_result` 或手工 `role="tool"` 消息回传。
- `Reply.message()` 生成的助手消息包含 OpenAI 格式的 `tool_calls`，可直接与 `role="tool"` 消息一起进入下一轮编码。

## 7. 图像输入

`image(source)` 生成内容块：`{"type": "image", "source": "data:<mime>;base64,..."}`（内容寻址的 Qwen 视觉投影由应用现有 `Reader` 处理，媒体必须是内联数据 URL）。

```python
from moe_turbo import image, load

raw = open("cat.png", "rb").read()
part = image("cat.png")       # 路径
part = image(raw)             # bytes / bytearray / memoryview
part = image("data:image/png;base64,...")          # 已有 data URL
part = image({"type": "image_url", "image_url": {...}})  # 原样复制已有内容块

with load() as moe:
    reply = moe.generate([
        {"role": "user", "content": [
            {"type": "text", "text": "描述这张图片。"},
            image("cat.png"),
        ]}
    ])
```

`Chat` 提供便捷参数 `images=`，可传单个来源或来源序列：

```python
chat = moe.chat(effort="off")
chat.send("描述这张图片。", images="cat.png")
chat.send("再看这两张。", images=[raw, "other.jpg"])
```

- `images=` 只能与字符串 `content` 或 `content=None` 搭配；若 `content` 已是内容块列表，请直接把 `image(...)` 放入列表（两者混用会抛出 `ValueError`）。
- 图片格式（PNG、JPEG、GIF、WebP、BMP、TIFF）根据文件头识别；空数据、未知格式或非法 data URL 会立即抛出 `ValueError`。
- 图片会随历史保留在 `chat.messages` 中；后续轮次重新编码时会再次投影这些图像。
- 其他内容块（例如手工构造的 `{"type": "video", "source": "data:video/...;base64,..."}`）会原样传递；视频需要相应的视觉解码器可用。

## 8. 取消

```python
import threading
from contextlib import closing

from moe_turbo import Cancelled, load

cancel = threading.Event()
with load() as moe:
    try:
        with closing(moe.stream("写一篇长文", effort="off", cancel=cancel)) as stream:
            for index, chunk in enumerate(stream):
                print(chunk.text, end="")
                if index == 20 and chunk.kind != "done":
                    cancel.set()
    except Cancelled:
        print("\n已取消")
    print(moe.generate("用一句话总结秋天。", effort="off").text)
```

- 传入 `cancel=threading.Event()` 后，可从任意线程调用 `cancel.set()`。已置位的取消事件在本轮提交给执行器前即触发 `Cancelled`。
- 在流式迭代中取消后，下一次 `next()` 抛出 `Cancelled`；`generate()`/`chat.send()` 同样抛出 `Cancelled`。
- 提前关闭已经开始的流会设置取消信号、关闭底层引擎流并释放执行槽。被取消的 `Chat` 轮次不会写入历史。
- 取消后模型仍可继续使用；重新发起下一次请求即可（请使用新的事件或清除事件）。

## 9. 释放与异常

```python
moe = load()
try:
    ...
finally:
    moe.close()

# 或
with load() as moe:
    ...
```

- `close()` 先通知活动请求取消，关闭暂停的流，等待正在执行的迭代步骤退出，再释放媒体与执行器。重复调用无副作用。关闭后调用 `generate`、`stream` 或 `chat.send` 抛出 `RuntimeError("Model is closed")`，也不会修改历史。
- 加载失败时，组装过程中已交付给加载器的资源会被关闭。修正设置或补齐资产后可以再次调用 `load()`。

```python
from moe_turbo import (
    Busy, Cancelled, CapacityError, InvalidAnswer, load,
)
```

| 异常 | 触发场景 |
| --- | --- |
| `ValueError` | 非法消息、选项、采样参数、停止序列、工具定义/Schema、图像内容、`plan` 字段或 `label`。 |
| `TypeError` | 参数类型错误（如 `messages` 不是字符串/消息序列、`cancel` 不是 `threading.Event`、工具不是映射）。 |
| `CapacityError` | 输入加请求输出超过模型上下文窗口；输入不会被截断。 |
| `Busy` | 并发队列或执行槽已满。 |
| `Cancelled` | 取消事件已置位或在生成过程中被设置。 |
| `InvalidAnswer` | 模型输出不符合工具调用约定或 Schema（未声明函数、参数错误、非法并行调用等）。 |
| `RuntimeError` | 模型已关闭或引擎未给出合法终态。 |

## 10. 组装边界与验证

- `moe_turbo` 不自行装配组件：`load()` 解析参数后调用 `windows/launch/composition.py` 中的组装方法 `Application.local(plan, label)`，取回 `(LocalModel, Formats)`。
- 该组装方法与 `Application.bind` 共用同一套编码器（`Qwen4Codec` + `ToolArguments(parse_tool_call)`）、格式化器（`Formats`）、媒体投影（`Reader`）、计量（`Meters`）与执行器（`PolyStrata`），不创建 HTTP 路由、凭据或监控。
- `Model` 的生成、取消与释放全部委托 `LocalModel.prepare/generate/close` 与 `Formats.request/checked`，与三套协议入口共享同一生成用例，不存在第二套采样、停止词或工具解析逻辑。
- `verification/loading/test_planning.py` 使用临时安装目录、模拟的 6、8、12、24 GB 显卡信息和真实推荐函数，检查普通窗口、1M、并发和配置覆盖。它不会启动 GPU 工作进程，不能证明这些机器的实际容量、速度或长文召回质量。
- `verification/loading/` 的生成测试使用真实 Qwen4 编码器与 `Formats`、脚本执行器和模拟媒体投影。缺少固定的 PolyStrata 源码或编码资产时，这部分会跳过。Windows 下可在项目根目录运行以下命令。

```powershell
.\.venv\Scripts\python.exe -m pytest verification/loading verification/machine/test_placement.py
```
