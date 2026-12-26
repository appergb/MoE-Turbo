# PLE 真实权重文件只读 I/O 队列校准

本目录是 `verification/ple/transfer/` 下的独立 C++20 工程，用来在真实大权重文件上比较两条**只读** PLE 行加载路径：

1. **native**：锁定上游 `.work/polystrata` 的 `strata::ngram::PleReader`，强制关闭全部行缓存（`cache_rows = 0`）、关闭 keep-alive、关闭故障延迟注入；默认沿用上游的 `io_thread = true` 和 `max_inflight = 256`，也支持 `--native-io-thread off` 做调用线程对照。
2. **direct**：精简的 Windows `Overlapped + IOCP` 直读臂。只有一个调用线程负责提交与收割，没有任何后台线程或生产者池；按 4 KiB 对齐、相同分组计划批量提交，QD 可配 `1..512`，支持跨页行，固定槽位/缓冲区的生命周期安全，读取完成后校验字节与页映射，出错时停止新提交并收割所有已在途完成事件。本机 POSIX 上另有一个 `posix-pread-test` 测试后端，只用于一致性测试，**不能当作 Windows Overlapped/IOCP 的结果**。

本任务不修改引擎、不修改任何已有工程文件，也不解析 GGUF。调用方直接给出 PLE 表的数据偏移、每行宽度和表行数。

---

## 1. 构建

工程没有额外第三方依赖，只需要 C++20 编译器、线程库、锁定上游源码目录 `POLY_ENGINE`（包含 `include/` 与 `src/`）：

- 必需文件：`${POLY_ENGINE}/src/ngram/ple_reader.cpp`、`${POLY_ENGINE}/src/platform/direct_file.cpp`、`${POLY_ENGINE}/include/strata/ngram/ple_reader.hpp` 等。
- 不指定 `POLY_ENGINE` 时，若 `<repo>/.work/polystrata/engine` 存在会自动使用它；若传入的是包含 `engine/` 的上游根目录也会自动定位其 `engine` 子目录。
- `POLY_ENGINE` 只读编译，不修改、不复制上游文件。

### Windows（MSVC 14.42 / Ninja，目标机）

在项目根目录打开 x64 开发者命令行。Windows 测试机的上游目录为 `.work\upstream\polystrata`。

```bat
cmake -S verification\ple\transfer -B .work\ple-transfer\build -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DPOLY_ENGINE=%CD%\.work\upstream\polystrata\engine
cmake --build .work\ple-transfer\build --parallel
```

- 如果使用 Visual Studio 生成器，去掉 `-G Ninja`，可执行文件通常在 `build\Release\` 下。
- 目标：`ple_transfer_bench`（校准 CLI）与 `ple_transfer_tests`（测试）。若只需校准程序，可加 `--target ple_transfer_bench`。
- 测试（会写入 `--tmp` 指定的真实目录，建议放 `.work\ple-transfer\tests`，不要指向权重目录）：

```powershell
.work\ple-transfer\build\ple_transfer_tests.exe --tmp .work\ple-transfer\tests
```

Windows 上测试会真实走 `direct_iocp_windows.cpp` 的 Overlapped/IOCP 路径和上游 `DirectFile` 的 Windows 路径，是上机校准前先跑一遍的最小验收。

### 本机（macOS/Linux，仅 POSIX 一致性验证）

本机 `PATH` 中没有系统 `cmake` 时可用仓库自带 `.venv/bin/cmake` 与 `.venv/bin/ninja`：

```bash
.venv/bin/cmake -S verification/ple/transfer -B .work/ple-transfer/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_MAKE_PROGRAM="$PWD/.venv/bin/ninja" \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
  -DPOLY_ENGINE="$PWD/.work/polystrata/engine"
.venv/bin/cmake --build .work/ple-transfer/build --parallel 4
.work/ple-transfer/build/ple_transfer_tests --tmp .work/ple-transfer/tests
```

本机没有 MSVC、Windows SDK，也没有交叉编译器，所以 `direct_iocp_windows.cpp` 只能在 Windows 上编译验证；本机只验证纯逻辑、POSIX 上游和测试后端。

---

## 2. CLI 参数

```
ple_transfer_bench --file PATH [options]
```

输入文件只读打开；程序自身不写任何输出文件，所有结果写到 stdout（需要保存时由调用方重定向到 `.work/ple-transfer/`，不要指向权重目录或其他盘）。

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `--file PATH` | 必填 | 真实权重文件；仅只读打开，不修改 |
| `--table-offset BYTES` | `0` | PLE 表第 0 行的字节偏移；支持十进制或 `0x` 十六进制 |
| `--table-rows N` | 自动 | PLE 表总行数，`1..4294967295`；省略时按 `(file_size - table_offset) / row_bytes` 推导（若表后还有数据，建议显式传入真实行数） |
| `--row-bytes N` | `72` | 每行 1–4096 字节。本仓库锁定的 Heretic-v3 UD-Q4_K_XL 表按每行 72 字节存储 |
| `--rows N` | `131072` | 本次工作负载请求的行数（含随机重复），`1..4294967295` |
| `--seed U64` | `1` | SplitMix64 随机种子；支持十进制或 `0x` 十六进制 |
| `--sort-rows on\|off` | `on` | 生成随机行后是否按行号升序排序再分组 |
| `--arms native\|direct\|both` | `both` | 运行的臂；也接受 `native,direct` |
| `--native-inflight N` | `256` | 原生 `PleReader` 的 `max_inflight`，`1..1024` |
| `--native-io-thread on\|off` | `on` | 原生 `PleReader` 的 `io_thread` 开关 |
| `--qd N[,N...]` | `256` | 精简直读臂队列深度，每项 `1..512`，可用逗号一次跑多个深度 |
| `--repeats N` | `1` | 测量重复次数，`1..10000` |
| `--warmup N` | `0` | 不计入输出的预热轮数，`0..10000` |
| `--json` | 关 | 输出 JSON Lines（`config`/`plan`/`run` 三种记录） |
| `-h`, `--help` | — | 显示帮助 |

行为说明：

- 每轮重复的执行顺序固定：先 `native`（若选中），再按 `--qd` 列表顺序逐个 `direct`。预热轮不入输出。
- `--qd` 列表中的队列深度会分别打开、测量、关闭直读句柄；打开句柄和准备计划不计入 `wall_s`。
- 退出码：`0` 成功；`1` 运行失败或字节/计数/计划校验失败；`2` 参数错误。
- 不解析 GGUF；真实参数（`--table-offset`、`--table-rows`、`--row-bytes`）由调用方从权重文件获取后传入。
- Windows 可执行入口用 `CommandLineToArgvW` 读取完整 UTF-16 命令行并转 UTF-8，随后所有文件路径以 UTF-8 转宽字符只读打开，含非 ASCII 字符的路径也可用。

### Windows 实机示例

仅适用于默认 Heretic-v3 UD-Q4_K_XL 权重的第二分片。已核对 `per_layer_token_embd.weight` 的张量头，其类型为 IQ4_NL，形状为 128 × 160,003,584，起始偏移为 192 字节。脚本只接受大小相符的单一分片。其他权重需要按各自的 GGUF 头重新设置参数。

```powershell
$weights = @(Get-ChildItem .runtime\model\weights\*UD-Q4_K_XL-00002-of-00002.gguf)
if ($weights.Count -ne 1 -or $weights[0].Length -ne 11520258240) { throw 'Unexpected PLE shard' }
.work\ple-transfer\build\ple_transfer_bench.exe `
  --file $weights[0].FullName --table-offset 192 --table-rows 160003584 --row-bytes 72 `
  --rows 131072 --seed 1 --sort-rows on --arms both --native-inflight 256 `
  --native-io-thread on --qd 8,32,64,128,256 --repeats 3 --warmup 1 --json |
  Set-Content .work\ple-transfer\calibration.jsonl -Encoding UTF8
```

本机合成夹具上的冒烟示例（只验证流程，不代表 Windows/NVMe 性能）：

```bash
.work/ple-transfer/build/ple_transfer_bench \
  --file .work/ple-transfer/manual-tests/fixture-0/table.bin \
  --table-offset 192 --table-rows 40000 --row-bytes 90 \
  --rows 4096 --seed 101 --arms both --native-inflight 16 \
  --qd 1,32,512 --repeats 2
```

---

## 3. 确定性工作负载与分组语义

1. 用 SplitMix64 从 `--seed` 生成 `--rows` 个 `rng.next() % table_rows` 的行号，保留重复；`--sort-rows on` 时按行号升序排序。
2. 分组与上游 `PleReader::issue` 对同一组行的语义一致：
   - 行字节地址 `at = table_offset + row * row_bytes`；
   - 对齐起始页 `first = floor(at / 4096) * 4096`；
   - 该行覆盖的页数决定 1 或 2 页（跨页行是 8192 字节）；
   - 共享同一个 `first` 页的多行合并成一个 `ReadJob`，`length` 取其中最大值（4096 或 8192），uses 保持输入顺序；
   - 所有 `ReadJob` 按 `offset` 升序排列。
3. 同一组行号分别交给：
   - native：整组作为一个 ticket 调用上游 `issue` + `collect`，上游内部执行相同的排序/合并；
   - direct：直接使用上面生成的计划，按计划依次/按 QD 窗口提交。
4. 校验：
   - native 统计必须与计划一致：`requests == rows`、`cache_hits == 0`、`reads == groups`、`dedup_rows == 计划 dedup`、`bytes == 期望传输字节`；
   - direct 统计必须一致：`jobs == submitted == completed_ok == groups`、`failed == 0`、`bytes == 期望传输字节`、`max_inflight <= qd`；
   - 第一条输出用只读缓冲文件回读做逐字节核对：行数不超过 200,000 且输出不超过 16 MiB 时逐行全量核对（`verify_scope=file-full`）；更大的工作负载按均匀分布抽取最多 256 个输入行核对（`verify_scope=file-sample`）。之后每条输出都与保留的参考输出逐字节全量比较（`verify_scope=full-cross`），不一致立即报错退出。
5. 文件尾可能不在 4 KiB 页边界：对齐读取可能超过 EOF，允许实际返回字节少于请求长度，但必须覆盖该 job 的全部行使用范围；`bytes` 记录实际传输字节（按每个 job 的 `min(length, file_size - offset)` 计）。若数据不足以覆盖任何行，视为短读失败。`requested_bytes` 是对齐计划请求字节总和，可能略大于 `bytes`。

---

## 4. 两臂实现要点

### native（`native_reader.cpp`）

- 直接编译锁定上游 `${POLY_ENGINE}/src/ngram/ple_reader.cpp` 与 `src/platform/direct_file.cpp`，不加补丁、不改上游。
- 调用 `PleReader::open(path, table_offset, table_rows, max_inflight, /*cache_rows=*/0, err, io_thread, row_bytes)`；随后显式 `set_keepalive(0, 0)`、`set_injected_delay_us(0)`。
- 行缓存容量恒为 0；校准统计若出现任何 `cache_hits` 会直接报错。
- 适配器在打开前清掉继承的 `STRATA_IO_THREADS`（与生产启动清除 `STRATA_*` 变量的约定一致），让上游 `DirectFile` 使用锁定的默认 4 个提交线程。
- Windows 上上游 `DirectFile` 自身使用无缓冲重叠 I/O + IOCP 和默认 4 个提交线程，`PleReader` 默认还有一个 I/O 工作线程；这些属于上游原实现，校准只测量其对外行为。

### direct Windows（`direct_iocp_windows.cpp`）

- 无后台线程：仅调用线程执行 `ReadFile` 提交和 `GetQueuedCompletionStatusEx` 收割。
- `CreateFileW(GENERIC_READ, FILE_SHARE_READ|WRITE|DELETE, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED|FILE_FLAG_RANDOM_ACCESS)`。
- 启动时通过 `FileStorageInfo` 探测扇区对齐；要求对齐不超过 4096（目标 NVMe 4Kn/512e 应为 4096），否则明确报错而不是静默改计划。
- 固定资源：`qd` 个 `Slot` 槽位（`OVERLAPPED` 位于结构体首地址）、`VirtualAlloc` 分配 `qd * 8 KiB` 页对齐缓冲（最大 4 MiB）；每个请求独占槽位直到其完成包被收割，绝不复用未完成请求的缓冲或 `OVERLAPPED`。
- 提交窗口：每次尽可能填满到 `qd` 个在途请求，然后按批（最多 64 条）收割完成并补充下一批；`64KiB` 对齐由 `VirtualAlloc` 保证，偏移/长度均为 4 KiB 倍数。
- 32/64 位文件偏移通过 `OVERLAPPED::Offset / OffsetHigh` 传递，支持超过 4 GiB 的真实大文件。
- 字节校验：完成状态必须是成功或 `STATUS_END_OF_FILE`，`transferred <= job.length` 且 `transferred >= job_required_bytes(job)`（覆盖所有 uses 的行尾）；满足后从该页缓冲按 `in_page` 拷贝各行到输出。
- 错误收割：`ReadFile` 立即失败（非 `ERROR_IO_PENDING`）或完成包状态/字节数不合格时，停止提交新请求，继续收割所有已发出的在途完成，释放槽位后返回失败；`close()` 可重入，仅在在途归零后释放缓冲并关闭端口/句柄。
- 诊断计数：`pending_submits`（返回 `ERROR_IO_PENDING`）、`immediate_submits`（`ReadFile` 立即返回 TRUE，但完成包仍进入 IOCP）、`immediate_failures`、`max_inflight`。
- 内存上界：direct 队列本身固定占用 `qd * 8 KiB` 对齐缓冲（`qd=512` 时 4 MiB）加 `qd` 个槽位与收尾计数，不为每个请求单独分配；延迟采样环最多 65,536 条。工作负载与输出另占 `rows * 4 B`（行号）、按分组数线性增长的 plan 数组（临时排序数组只在建计划期间存在），以及每个输出缓冲 `rows * row_bytes`（交叉比对时保留参考/当前两份）。原生臂另含上游 `max_inflight * 8 KiB` slab 与上游自身队列结构。需要控制峰值内存时减小 `--rows`。

### POSIX 测试后端（`direct_pread_posix.cpp`）

- `backend=posix-pread-test`；单线程同步 `pread`，按相同计划、相同组装与校验代码执行；macOS 上尝试 `F_NOCACHE`。
- 仅用于本机验证计划/组装/输出一致性/错误回收，不提供并发队列语义，也**不得**将其吞吐与 Windows IOCP 或实机 NVMe 结果混用。

---

## 5. 输出字段

文本模式每条 `run` 与 JSONL 的 `"type":"run"` 记录包含：

| 字段 | 含义 |
| --- | --- |
| `arm`, `backend` | `native` / `direct` 与具体后端名；`direct` 在 Windows 应为 `win-iocp-direct`，本机 POSIX 为 `posix-pread-test` |
| `repeat`, `qd` | 重复序号（1 起）与队列深度（native 为 `max_inflight`） |
| `sector_alignment` | direct 探测的卷对齐（native 为 0，未暴露） |
| `rows`, `groups`, `dedup_rows`, `cross_page_groups` | 请求行数、分组数（实际读请求数）、因共享起始页省略的行数、跨页 job 数 |
| `requested_bytes`, `bytes` | 对齐计划请求字节总和、实际传输字节（`MiB/s` 用 `bytes` 计算） |
| `wall_s` | 该臂本次操作墙钟时间（秒）：direct 为每轮重建分组计划 + 提交/收割 + 组装，native 为 `issue` + `collect`（含上游内部排序/合并）；不含打开文件、输出缓冲预填充、哈希、文件回读与交叉校验 |
| `iops` | `groups / wall_s` |
| `mib_s` | `bytes / 1048576 / wall_s`（二进制 MiB/s） |
| `read_p50_us`, `read_p95_us`, `read_p99_us`, `read_mean_us` | 每请求从提交到收割的延迟统计（采样环最多 65536 条） |
| `submit_us`, `wait_us`, `assemble_us`, `group_us` | 提交调用累计耗时、等待/收割累计耗时、输出组装拷贝累计耗时、本轮计划重建耗时（direct 的 `group_us` 已计入 `wall_s`；native 的上游分组开销无法从 API 单独拆出，`group_us=0` 且已含在 `wall_s` 中；两臂内部统计定义仅作诊断） |
| `max_inflight` | direct 实际达到的最大在途数；native 不记录，输出 0 |
| `cache_hits` | native 必须为 0（全关行缓存校验）；direct 恒为 0 |
| `pending_submits`, `immediate_submits`, `immediate_failures` | direct Windows 的异步提交/立即失败诊断；native/POSIX 为 0 |
| `failed` | direct 失败 job 计数；成功必须为 0 |
| `verified`, `verify_scope` | 字节与计划校验结果；`file-full`、`file-sample` 或 `full-cross` |
| `output_hash` | 全部输出行的 FNV-1a 64 摘要，两臂一致时可快速核对 |

`config` 与 `plan` 记录给出文件大小、有效表参数、计划分组/去重/跨页/字节数以及建计划耗时 `plan_ms`。JSONL 每行都是完整 JSON 对象，可按 `"type"` 过滤。

计时口径：两臂的 `wall_s` 都包含各自按同一组行做排序/分组计划的开销——direct 在每轮测量内重新调用同一 `build_plan` 生成计划（其耗时单列为 `group_us` 并计入 `wall_s`），native 的 `wall_s` 覆盖 `issue` + `collect`（上游内部排序/合并无法单独拆出，已包含在 `wall_s` 中）。两者都不含文件打开、输出缓冲预填充、哈希、文件回读与交叉校验；`iops = groups / wall_s`、`mib_s = bytes / 1048576 / wall_s` 都按该总墙钟计算。

---

## 6. 只读与无副作用保证

- 校准程序只以只读方式访问 `--file`：文件元数据查询、上游 `DirectFile`（Windows `GENERIC_READ` / POSIX `O_RDONLY`）、`direct`（Windows `GENERIC_READ` / POSIX `O_RDONLY`）、文件回读校验时的只读 `std::ifstream`。
- 校准程序不调用任何创建/写入/截断/删除接口，不生成临时文件；结果只写到 stdout。
- 测试程序仅在 `--tmp`（或 `PLE_TRANSFER_TMP`）目录下创建合成夹具，测试结束自动清理（`PLE_TRANSFER_KEEP_TMP=1` 可保留排查）；不要将 `--tmp` 指向权重目录。

---

## 7. 本机已验证与剩余未测

### 本机已实测（macOS arm64，Apple Clang 21，锁定上游 `12c2c95c` 的 POSIX 路径）

- 使用 `.venv/bin/cmake` + Ninja 独立配置与构建成功，无告警。
- `ple_transfer_tests` 8/8 通过，`ctest` 全部通过：
  - 确定性行生成、排序、重复；
  - 分组语义（4 KiB 页首分组、8 KiB 跨页、重复行、乱序作业排序、64 位偏移拆分）；
  - `validate_plan` / `validate_direct_request` 拒绝篡改与越界；
  - 页缓冲到输出行的组装一致性；
  - CLI 参数默认值、十六进制/范围/非法参数；
  - 部分 EOF 接受、短读失败、EOF 立即/完成错误后在途收割与复用、关闭后可重开；
  - 四种几何（`offset=192,row_bytes=72`、`offset=192,row_bytes=90`、`offset=0,row_bytes=160`；`offset=4051,row_bytes=110`）的非页对齐夹具上，native（含 caller-thread）与 direct 各 QD（1/7/64/512）输出与独立模式真值逐字节一致、统计一致；
  - 校准文本/JSON 输出、预热/重复、第一条输出按夹具规模做 `file-full` 校验与后续 `full-cross` 比较、非法配置拒绝。
- 合成夹具上的 CLI 冒烟运行两臂输出哈希一致、`verified=1`。这些是本机 POSIX 结果，**不能作为 Windows 或目标 Kingston NV2 的吞吐数据**。

### 剩余未测（需在 Windows 目标机完成）

1. `direct_iocp_windows.cpp` 的 MSVC 14.42 / Windows SDK 首次编译与链接（本机没有 Windows 工具链，未编译过该平台文件）。
2. 上机先跑 `ple_transfer_tests --tmp .work\ple-transfer\tests`，确认 Windows IOCP 路径的异步窗口、部分 EOF、错误收割与复用全部通过。
3. 目标 NV2 的 `FileStorageInfo` 扇区对齐探测结果（预期 4096；如大于 4096 程序会明确拒绝，需要另行调整对齐策略）。
4. 真实大文件（>4 GiB 偏移、真实 GGUF 分片内 PLE 偏移/行数/行宽）的只读读取与两臂逐字节交叉验证；当前仅有 64 位偏移纯逻辑测试与小夹具。
5. 原生 256 inflight 与 direct 各 QD（1..512）在目标机上的真实 IOPS、MiB/s、wall、延迟分布、`pending_submits`/`max_inflight` 诊断；本机 POSIX 数字不代表 Windows 表现。
6. Windows 上原生 `PleReader` 与 direct 对非页对齐 EOF 尾页的实际完成状态（测试夹具已覆盖该形状，上机复验）。
7. 重复/预热后的稳定性、SSD 热状态与不同 `--rows`、`--seed` 下的统计方差；错误注入仅覆盖 EOF/短读/非法请求，未覆盖设备掉盘等极端错误。
8. 多分片/多文件 PLE 表不在单次调用内处理；每次只校准调用方给出的一个真实文件范围和参数。

---

## 8. 目录结构

```
verification/ple/transfer/
├── CMakeLists.txt             独立 CMake 工程（唯一缓存变量 POLY_ENGINE）
├── README.md                  本文件
├── plan.hpp / plan.cpp        确定性行、分组计划、组装、期望字节、统计 helpers（纯 C++）
├── direct_reader.hpp          direct 臂端口与统计结构
├── direct_iocp_windows.cpp    Windows Overlapped + IOCP 精简实现
├── direct_pread_posix.cpp     POSIX 测试后端（仅本机一致性测试）
├── native_reader.hpp / .cpp   锁定上游 PleReader 适配器（强制 cache_rows=0）
├── benchmark.hpp / .cpp       校准编排、校验与文本/JSON 输出
├── cli.hpp / .cpp             CLI 解析
├── main.cpp                   组装根
└── tests/ple_transfer_tests.cpp  纯逻辑 + 文件夹具 + 两臂一致性测试
```
