# 同精度状态验证探针

本切片用于证明“优化前后数学状态完全相同”，而不是只看输出 token 或 logits。它由两部分组成：

1. **`inference/verification/`**：本机运行驱动（只拼确定性的命令行/环境变量并驱动本地引擎进程）。
2. **`verification/state_probe/`**：离线严格校验、按类别摘要、比较、导出参考状态记录，以及无补丁的 `SAVE` session 文件解析比较。

所有工具只使用 Python 标准库，不联网、不加载权重、不调用远端。

## 差异定位

两次真实捕获会核对输入、输出与权重摘要。若输出不同，报告将标明从 1 开始的首个不同词元位置，不输出词元内容。一方提前结束时，指向较短输出之后的第一个位置。

GDN、卷积与 QSA 索引尾部按层号和执行轮次的数值排序。首次不同的 FP32 分区和能够确认布局的首行 FP16 键或值附带逐元素最大绝对误差、均方根误差与相对 L2 误差。指标只统计两边均有限的元素，非有限值单独计数，参考范数为零时相对误差留空。这里的数值只描述首处分区或首行。正负零的表示不同仍判为逐位失败。若输出词元已分歧，后续状态反映不同序列，不能用于衡量算子误差。

## 先判断现有协议能做什么

上游 `.work/polystrata` 的 `Engine` 已有 `save_state()` / `save_rows()`，并且 `main.cpp --serve` 的 `SAVE <path>` 会把 `Conversations::save()` 的内容写入 session 文件：其中确实包含：

- 每个 checkpoint 的完整 FP32 递推状态（GDN 循环矩阵、卷积尾部、QSA 索引未满块尾部、PLE 历史）；
- `[0, pos)` 的 KV 原始行字节（含 QSA 索引池行，按引擎自己的 `row_format_tag` 布局）；
- token 序列、checkpoint 位置与 64 位尾部哈希。

因此，**仅验证 GDN/卷积/KV/索引状态时**可以不改源码，直接用现有协议：

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m inference.verification session-save \
  --exe build/native/strata-poly --model .runtime/model/xxx.gguf \
  --tokens 1,2,3 --max-new 16 --session-out /tmp/a.poly

PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m verification.state_probe session-inspect /tmp/a.poly
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m verification.state_probe session-compare /tmp/a.poly /tmp/b.poly
```

`session-compare` 会校验尾部哈希、解析每个 checkpoint 状态与 KV 行，按 checkpoint 索引、字节偏移和 KV 行偏移报告首个差异。

但现有 session 文件有两个缺口：

- session 文件只按 `binds` 绑定模型/引擎配置，不能逐层区分 GDN、卷积、QSA 索引尾部、KV 与 PLE；也不包含 **QSA 选中的逻辑块** 或 **每层路由序列**。
- `Conversations::save()` 会把 token/checkpoint 元数据混在同一个文件里，且文件绑定 `STRATA_VERSION` 等构建信息。

所以另提供一个**完全可选、默认关闭**的 debug-only 补丁：`upstream/patches/state-probe.patch`。

## 补丁概览

补丁基于当前 `.work/polystrata/engine/src/poly` 已叠加 KV / expert-pipeline 补丁后的状态生成，涉及文件（均为新增或加法修改）：

| 文件 | 修改 |
| --- | --- |
| `engine/src/poly/state_probe.hpp` | 新增：`StateProbe` 环境变量开关、事件行格式化、确定性 `meta.json` 生成、文件写出辅助 |
| `engine/src/poly/engine.hpp` | 增加 `state_probe_emit()` / `state_probe_layout_json()` 与 `StateProbe state_probe_` 成员 |
| `engine/src/poly/engine.cpp` | `load()` 读取环境变量；`state_probe_emit()` 复用现有 `save_state()` / `save_rows()`；host 路由路径记录 router 事件 |
| `engine/src/poly/qwen4.hpp` / `qwen4.cpp` | 输出 Qwen4 状态区段 manifest；`route_card()` / `attn()` / `attn_stream_qsa()` 的 CUDA 事件采集 |
| `engine/src/poly/main.cpp` | `--tokens` 的 `once()` 与 `--serve` 单请求完成后（DONE 已输出/计时结束后）调用 `state_probe_emit()` |
| `engine/src/poly/logits_dump.cpp` | 评估完成后调用 `state_probe_emit()` |

**默认路径行为**：环境变量 `MOE_TURBO_STATE_PROBE_DIR` 未设置时，`state_probe_` 不激活，所有钩子只做布尔判断并立即返回，不改变引擎数值路径、选项或输出。`MOE_TURBO_STATE_PROBE_EVENTS=1` 是**额外诊断模式**，会在 `Engine::load()` 中强制 `opt_.graphs = false` 以便 host 侧读取设备缓冲；该模式不能用于计时。

## 环境变量与模式

| 变量 | 含义 |
| --- | --- |
| `MOE_TURBO_STATE_PROBE_DIR` | **唯一总开关**。非空目录路径；未设置/空 = 完全关闭 |
| `MOE_TURBO_STATE_PROBE_EVENTS` | 仅当值为 `1` 时开启 router/QSA 事件日志（目前为 CUDA host 构建实现；其他后端事件为空） |
| `MOE_TURBO_STATE_PROBE_MAX_EVENTS` | 事件行上限（默认 1,000,000）；超出会写 `event_overflow=true` 并阻止严格通过 |

### 模式 1：快照（生产路径，不关图）

只设置 `MOE_TURBO_STATE_PROBE_DIR`。在请求完成后（`DONE` 及其耗时已经算出并打印之后）调用现有 `save_state()` / `save_rows()`：:

- `state.bin`：`state_bytes()` 字节，来自引擎原有 checkpoint 路径；
- `rows.bin`：`pos * row_bytes()` 字节，来自 `save_rows()`，按固定 256 行一块写出（`meta.row_piece_rows = 256`）；
- `meta.json`：确定性元数据与布局 manifest。

Qwen4 的 manifest 明确列出状态区段（唯一有效字节，无空隙）：

- `sections`（`state_n_floats` 对应的 FP32 区域）：
  - `gdn_recurrent`：每 `(layer, pass)` 的 `v_heads * s_dim * s_dim` 个 FP32（GDN 循环矩阵）；
  - `conv`：每 `(layer, pass)` 的 `3 * conv_dim` 个 FP32（卷积尾部）；
  - `ple_hist`：PLE 历史；
  - `draft_hidden`：存在草稿块时的 draft hidden。
- `extra_sections`（`extra_bytes` 区域）：
  - `ple_prev_tokens`：PLE 前 n-gram token；
  - `qsa_index_tail`：每 `(layer, pass)` 的未满索引块原始尾部（由 `save_slots()` 先清零再写入尾部）。

离线校验器要求 f32 模式下所有区段**恰好无间隙、无重叠覆盖** `state_n_floats*4 + extra_bytes == state_bytes`；因此指针、未初始化 padding、时间戳、随机值、模型路径等不可能进入被比较的类别摘要。`rows.bin` 使用引擎自己的 `save_card_rows()`：compact 索引路径的零填充是显式 `memset` 的确定性字节；只保存 `[0, pos)` 有效行，不含 ring 中未写入的行。

### 模式 2：快照 + 事件（debug-only）

同时设置 `MOE_TURBO_STATE_PROBE_EVENTS=1`：

- `events.jsonl` 每行一个确定性 JSON 对象，字段与顺序固定：
  - `{"type":"router","layer":L,"position":P,"ids":[...],"weight_bits":["xxxxxxxx",...]}`：`weight_bits` 是 FP32 原始位模式的 8 位小写十六进制字符串，避免十进制格式歧义；
  - `{"type":"qsa","layer":L,"position":P,"count":N,"blocks":[...]}`：`blocks` 保持选择器返回顺序（顺序影响后续 attention 归约顺序）。
- 采集点（只在 `!recording_ && !in_step_ && !event_overflow` 且单 token `n == 1` 时）：
  - 路由：`Qwen4::route_card()`（设备路由结果同步 D2H 拷贝）与 `Engine::route_host_batch()`（host 路由结果直接复制）；
  - QSA 选择：`Qwen4::attn()`（标准全缓存/普通 attention 路径，`use_qsa` 为真时）与 `Qwen4::attn_stream_qsa()`（host-KV 流式 QSA 路径）。
- 明确限制（缺失类别永远不会被判 `pass`）：
  - 事件采集仅在 CUDA host 构建编译实现；Metal/SYCL/HIP 构建不采集事件；
  - 当前只记录单 token `eval` 步骤（正常单流 decode 与 `poly_logits_dump --greedy/--decode` 的逐 token 步骤）；多 token prefill batch、`rows_of_`（`attn_rows`）、`--batch` 多序列 `step`、BasinKV 路径不采集事件；
  - QSA 选中块只在稀疏路径实际发生时采集（短上下文落入 dense 路径时不会产生 `qsa` 事件，需要上下文超过 `qsa_dense_limit`）；
  - 事件模式同步设备且禁用 CUDA graph，**只用于状态核对，不能用于性能计时**；计时请在未设置任何 `MOE_TURBO_STATE_PROBE_*` 环境变量的进程里单独进行。

## 计时分离

- 快照写出发生在 `once()` / `--serve` 请求完成、`DONE` 行及其 `prompt_ms`/`decode_ms` 已经计算或打印之后，不影响 `DONE` 中的计时字段与 stdout 协议。
- 探针的诊断输出只写 `stderr` 与 `MOE_TURBO_STATE_PROBE_DIR` 文件。
- 事件模式会在每层做同步，导致 decode 变慢并改变调度；验收性能时必须关闭探针。

## 使用范围说明

- 探针通过直接启动本地引擎可执行文件（`inference.verification` 驱动或手工设置环境变量运行 `poly_logits_dump` / `strata-poly`）生效。
- 现有 `inference/execute/polystrata.py` 的 `environment()` 会按设计移除继承的 `STRATA_*` / `MOE_TURBO_*` 变量；服务适配层不是探针的入口，也不能把探针当生产默认行为。
- 事件日志按 `(position, layer, type)` 排序后严格比较；同一事件内的 `ids`、`weight_bits`、`blocks` 顺序保持引擎返回顺序原样比较。

## 集成步骤（Windows）

现有 `upstream/prepare.py` 会应用 `expert-pipeline.patch`、`temporal-video.patch`、`kv-prefetch.patch`。`state-probe.patch` 必须作为**最后一个代码补丁**应用在已叠加的上游树上（因为 `qwen4.cpp` 等文件已有前面补丁的上下文）：

```bash
# 1) 先按原流程准备/更新上游树（示例目录）
python upstream/prepare.py --directory .work/upstream/polystrata

# 2) 在已叠加的上游树上检查并应用状态探针补丁
git -C .work/upstream/polystrata apply --check --whitespace=error \
  "$(pwd)/upstream/patches/state-probe.patch"
git -C .work/upstream/polystrata apply --whitespace=error \
  "$(pwd)/upstream/patches/state-probe.patch"
```

注意：

- `state-probe.patch` 生成自当前 `.work/polystrata/` 最新叠加状态；如果 `prepare.py` 将来更新 `qwen4.cpp` / `qwen4.hpp`（其 hash 在 `upstream/polystrata.toml` 的 `kv_inputs` 中），需要基于新的叠加树重放本补丁的 additive hunks 或重新生成补丁。
- **不要**在再次运行 `prepare.py` 之前应用本补丁，否则 `prepare.py` 的输入 hash 校验会因 `qwen4.cpp`/`qwen4.hpp` 被本补丁修改而拒绝；应用顺序固定为：上游 overlay → `state-probe.patch`。
- 补丁只新增 `state_probe.hpp` 与 additive hunks，不动 `CMakeLists.txt`；正常重建 `strata-poly` 和 `poly_logits_dump` 即可。

## 使用示例

### 1. 用 `poly_logits_dump` 抓快照（推荐）

```bash
# 基线/候选分别设置 capture 目录，输入与参数完全一致
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m inference.verification logits-dump \
  --exe build/native/poly_logits_dump --model .runtime/model/xxx.gguf \
  --tokens 1,2,3,4,5 --greedy 4 --kv fp16 \
  --capture-dir .work/state-probe/baseline
# 候选侧把 --capture-dir 换成 .work/state-probe/candidate
```

需要 QSA 选中块/路由序列时增加 `--events`（或直接设置 `MOE_TURBO_STATE_PROBE_EVENTS=1`），并用足够长的上下文使 QSA 进入稀疏路径（如 prompt 超过约 2052 tokens，取决于模型 `idx_top_k_`/`idx_block` 配置）。

### 2. 用 `strata-poly --tokens` 抓快照

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m inference.verification tokens \
  --exe build/native/strata-poly --model .runtime/model/xxx.gguf \
  --tokens 1,2,3,4,5 --max-new 8 --kv fp16 \
  --capture-dir .work/state-probe/baseline
```

### 3. 校验与严格比较

```bash
# 校验单个 capture（manifest、边界、事件 schema、类别摘要）
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m verification.state_probe inspect \
  .work/state-probe/baseline --print-json

# 严格比较；默认要求 gdn + conv + kv，可用 --require 追加 qsa_index_tail/ple/router/qsa 等
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m verification.state_probe compare \
  .work/state-probe/baseline .work/state-probe/candidate \
  --require qsa_index_tail --require router --require qsa \
  --json-out .work/state-probe/compare.json

# 导出为 verification.reference 的 states JSONL 记录，可直接用 strict.py 比较
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m verification.state_probe export-states \
  .work/state-probe/baseline --sample-id sample-1 \
  --input-sha256 <64hex> --out .work/state-probe/baseline.states.jsonl
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m verification.reference states \
  --variant ref=.work/state-probe/baseline.states.jsonl \
  --variant cand=.work/state-probe/candidate.states.jsonl \
  --compare engine:ref:cand --require-state gdn --require-state conv --require-state kv
```

退出码与 `verification.reference` 一致：`0=pass`，`1=fail`（字节/事件/配置不兼容或缺失非必需类别的一侧），`2=incomplete`（文件缺失/损坏、事件溢出、非 f32 检查点、缺少必需类别等，绝不判 pass）。

### 4. 无补丁对照（现有 `SAVE` session）

见上文 `inference.verification session-save` 与 `verification.state_probe session-compare`；session 解析器会验证尾部 64 位哈希、检查 `state_bytes`/`row_bytes`/token 序列/checkpoint 位置，并定位首个差异字节。

## 比较语义与诚实边界

- **兼容性检查**：比较前必须一致的字段包括 `position`、`checkpoint_dtype`、`checkpoint_packed`、`gdn_state_bf16`、`row_bytes`、`row_piece_rows`、`kv_format`、`row_format_tag`、`events_enabled`、`state_n_floats`、`extra_bytes`。任何不一致都会直接 `fail`，不会把不同存储布局的字节强行比较。
- **非 FP32 状态**：`checkpoint_dtype != f32` 或 `gdn_state_bf16=true` 会被标为问题并使严格比较 `incomplete`（GDN f32 要求见验收契约）。请用 `--checkpoint-dtype f32` 且不要开启 `STRATA_POLY_CUDA_GDN_STATE_BF16=1`。
- **事件缺失**：`router`/`qsa` 类别只有开启 `EVENTS=1` 才存在；如果一侧有另一侧没有，兼容性失败；如果两侧都未开启但命令行 `--require router`，则 `incomplete`；如果事件溢出或行数不符，也会被拒绝。
- **QSA 事件诚实性**：只有确认调用过 `q4_qsa_topk` 且 `qsa_sel_ids_`/`qsa_sel_count_` 有效的路径才写事件；未进入稀疏路径的层不会伪造空选择或全零选择。`count` 超出 `[0, qsa_sel_cap_]` 时跳过该事件并写 stderr 警告（严格验证配置应使用足够长上下文使事件齐全）。
- **当前未覆盖**：本补丁不改变也不验证采样随机流；`--batch > 1`、多卡 `--layer-split`、多 token prefill 事件序列、BasinKV 的 QSA 事件需要后续扩展。当前单卡/单请求快照路径可用。

## 本机已做与未做的验证

本机（macOS，无 CUDA/模型权重）已验证：

- `state_probe.hpp` 使用 `clang++ -std=c++20 -Wall -Wextra -Werror` 独立编译通过，并通过独立 harness 生成真实格式的 `meta.json`/`state.bin`/`rows.bin`/`events.jsonl`，被 Python 侧 `inspect`/`compare` 正确读取并定位差异；
- `SessionHasher` Python 实现与按上游 `conversation_file.cpp` 复刻的 C++ 实现逐位一致；
- 补丁在 `.work/polystrata` 当前叠加树的文件副本上 `git apply --check --whitespace=error` 通过，且 `qwen4.cpp`/`qwen4.hpp` 的上下文偏移已按最新树重新生成；
- `pytest verification/state_probe` 全部通过，`ruff check verification/state_probe inference/verification` 通过。

**未在 Windows/CUDA 实测**：由于本机没有 CUDA 工具链与模型文件，未编译完整引擎，也未实际运行 `state_probe_emit()` 生成真实 Qwen4 快照/事件。请在 Windows 构建后先跑一个短 prompt 的 `logits-dump` / `tokens` 快照并用 `inspect` 检查 manifest 区段覆盖，再跑长上下文 `--events` 验证 QSA 事件与路由序列。

## 重复独立进程的状态检查

`verification.state_probe.live` 接受 `--compare <对照名> --repeat N`。先准备同一个输入的参考快照，再指定用于本组测试的计划。每次比较都重新启动诊断程序，不在相邻两次之间滚动基准。示例使用同一个已归档的输入序号复验新构建，每次运行使用新的名称。

```powershell
.venv\Scripts\python -m verification.state_probe.live reports\run.jsonl base --index 2 --limit 16 --events --plan baseline.json
.venv\Scripts\python -m verification.state_probe.live reports\run.jsonl check --index 2 --limit 16 --events --plan candidate.json --compare base --repeat 8
```

`reports/state-series-check.json` 保留每轮的输出和状态摘要，以及失败轮次各类第一个差异的位置。输入和输出按词元重新计算摘要。参考快照必须独立，候选二进制与同一组内的计划差异保持固定。任一轮真实差异会让本组不能通过。证据缺失单独标为 incomplete。设置 `--length` 会生成新长度的诊断输入，不能用来宣称复现原始吞吐。真实代码仓库题需提供冻结语料目录，无法覆盖输入长度。
