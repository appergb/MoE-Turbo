# 专家驻留显存复验

## 主机测试

在工程根目录运行。补丁回环使用 `verification.setup.pinned_sources` 和锁定的上游输入，按登记顺序应用所有补丁，回退到目标补丁，再执行正反向检查和逐文件 SHA-256 校验。缺少锁定源时该项会跳过，不能视为通过。

```bash
.venv/bin/python -m pytest -q verification/experts/reclaim
.venv/bin/ruff check verification/experts/reclaim
.venv/bin/cmake -S . -B .work/reclaim-test -DBUILD_TESTING=ON
.venv/bin/cmake --build .work/reclaim-test --target residency_reclaim_contract --parallel 1
.venv/bin/ctest --test-dir .work/reclaim-test -R '^residency_reclaim_contract$' --output-on-failure
```

主机合同覆盖选项解析、少行和批量容量、整数边界、两个独立借用视图、扩容后所有权、快照缺页和部分映射回滚。Clang 测试另含 C++17、C++20、ASan+UBSan、TSan 和 Windows 宏兼容性。它们不能判断 CUDA 内核精度或实际命中率。

## 独立 CUDA 检查

在 Windows x64 开发者 PowerShell 中运行，要求能调用对应的 MSVC 和 CUDA 工具链，显卡空闲。当前目标为 RTX 4070 Laptop。工作目录、临时文件和 CUDA 缓存都放在 D 盘。

```powershell
Set-Location D:\MoE-Turbo
$env:TEMP = $env:TMP = "$PWD\.work\tmp"
$env:CUDA_CACHE_PATH = "$PWD\.work\cache\cuda"
New-Item -ItemType Directory -Force -Path $env:TEMP,$env:CUDA_CACHE_PATH | Out-Null
nvcc -std=c++17 -O2 -arch=sm_89 -I. verification/experts/reclaim/reclaim_device_check.cu -lcuda -o .work/reclaim_device_check.exe
if ($LASTEXITCODE) { throw 'CUDA build failed' }
.\.work\reclaim_device_check.exe
if ($LASTEXITCODE) { throw "Device check returned $LASTEXITCODE" }
```

检查一次捕获后跨 20 轮 VMM 出借和恢复的图重放。逐轮比较合成输出，在池已满时调用真实快照映射策略，验证保留、清空和恢复数据，最后检查页数守恒。期望 `parity=EXACT_0_ULP` 和 `PASS`。退出码 77 表示硬件缺少 VMM。128 MiB 门槛基于合成分配和设备空闲量读数，其他进程会干扰结果。此处没有运行模型，不能用图重放微秒数推算解码速度。

## 模型对照

以下步骤使用新名称，保留原有计划及实验，仅追加一项回收模式。启动器会丢弃继承的 `MOE_TURBO_*` 变量。改过补丁后先按[工程构建说明](../../../docs/SETUP.md)重建生产引擎。状态测试另需同版诊断构建 `build\probe\strata-poly.exe`。

```powershell
Set-Location D:\MoE-Turbo
$base = 'verification\workloads\rtx4070-laptop.json'
$tag = Get-Date -Format 'yyyyMMdd-HHmmss'
foreach ($mode in 'audit','workspace','full') {
    $plan = Get-Content -Raw $base | ConvertFrom-Json
    $plan.experiments += "reclaim-$mode"
    $plan | ConvertTo-Json -Depth 8 | Set-Content -Encoding UTF8 ".work\$tag-$mode.json"
}
.\MoE-Turbo.cmd bench --plan ".work\$tag-audit.json" --name "$tag-audit" --lengths 16384 --limit 16 --repeat 1 --warmup 0
.\MoE-Turbo.cmd bench --acceptance --plan $base --name "$tag-base"
.\MoE-Turbo.cmd bench --acceptance --plan ".work\$tag-workspace.json" --name "$tag-workspace"
.\.venv\Scripts\python -m verification.acceptance compare --baseline "reports\$tag-base.jsonl" --candidate "reports\$tag-workspace.jsonl" --min-cold-input-tokens 16384 --min-output-tokens 1024 --min-repeats 10 --json-out "reports\$tag-compare.json"
.\.venv\Scripts\python -m verification.state_probe.live "reports\$tag-base.jsonl" "$tag-state-base" --index 1 --limit 16 --events --plan $base
.\.venv\Scripts\python -m verification.state_probe.live "reports\$tag-base.jsonl" "$tag-state-workspace" --index 1 --limit 16 --events --plan ".work\$tag-workspace.json" --compare "$tag-state-base" --repeat 3
```

`--acceptance` 在未达到速度目标时也会返回非零状态，需保留原始报告区分速度不足和执行错误。状态探针对照复用相同输入，`--events` 会关闭图捕获，不能用于计时。另做一对不带 `--events` 的状态检查以覆盖图重放。再将候选计划和名称换为 `full` 独立复验。

逐条核对输入和输出摘要、完成原因、路由、QSA、GDN、卷积、KV、索引尾部和 `state_raw`。单独记录实际驻留数、`expert_hits / expert_requests`、预填充与解码吞吐。核对暂存区出借和恢复次数，以及快照回退，保留原有显存余量。覆盖多轮请求、短提示与长提示切换、17–31 行、窗口部分接受和异常回收。缺项或差异都不能判为无损。回退时使用原 `$base` 计划重启引擎。
