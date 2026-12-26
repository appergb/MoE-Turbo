"""Chinese logical reasoning tasks with provably unique, deterministic answers."""

from __future__ import annotations

from ..domain.models import TaskSpec, TurnSpec

ZH_LOGIC_SCHEDULE = TaskSpec(
    id="zh_logic_schedule_assignment",
    domain="zh_reasoning",
    title="中文多约束排班逻辑推理",
    description="Unique 5-person x 5-task x 5-day constraint satisfaction puzzle in Chinese.",
    system_prompt="你是一名擅长严密逻辑推理的专家。请逐步推导并在末尾给出唯一确定的 JSON 结论。",
    turns=(
        TurnSpec(
            turn_id="solve_schedule",
            user_prompt=(
                "五位工程师（甲、乙、丙、丁、戊）在第 1 天到第 5 天每天恰好各安排一位，"
                "每人负责一项互不相同的验收模块（路由验证、冷前缀、长上下文、工具约束、持续压测）。已知全部 6 条约束：\n"
                "1. 丙负责「长上下文」，且安排在第 3 天。\n"
                "2. 乙安排在丁之前，且乙与丁之间恰好隔着 2 天（即 丁的天数 - 乙的天数 = 3）。\n"
                "3. 戊负责「路由验证」，且安排在乙的紧邻后一天（即 戊的天数 = 乙的天数 + 1）。\n"
                "4. 「冷前缀」安排在「工具约束」的紧邻前一天（即 工具约束的天数 = 冷前缀的天数 + 1）。\n"
                "5. 甲不在第 1 天，也不负责「冷前缀」。\n"
                "6. 「持续压测」不在第 2 天，也不在第 5 天。\n\n"
                "请推导出唯一排班方案，并输出一个 ```json 代码块，包含：\n"
                "- `slots`: 对象，键为字符串 `\"1\"` 到 `\"5\"`，每个值为 `{\"person\": \"...\", \"task\": \"...\"}`\n"
                "- `day1_task` (str): 第 1 天执行的模块名\n"
                "- `day5_person` (str): 第 5 天值班的工程师\n"
                "- `tool_day` (int): 「工具约束」所在的天数（1..5）\n"
            ),
            max_tokens=1024,
            expected_json={
                "slots": {
                    "1": {"person": "乙", "task": "持续压测"},
                    "2": {"person": "戊", "task": "路由验证"},
                    "3": {"person": "丙", "task": "长上下文"},
                    "4": {"person": "丁", "task": "冷前缀"},
                    "5": {"person": "甲", "task": "工具约束"},
                },
                "day1_task": "持续压测",
                "day5_person": "甲",
                "tool_day": 5,
            },
        ),
    ),
    tags=("core", "zh_reasoning"),
)

ZH_LOGIC_FAULT_DIAGNOSIS = TaskSpec(
    id="zh_logic_fault_diagnosis",
    domain="zh_reasoning",
    title="中文真假探针故障定位与有向依赖传播推理",
    description=(
        "Provably unique truth-teller/liar fault identification over 5 probes combined with "
        "directed downstream dependency propagation (upstream edges must not be reversed)."
    ),
    system_prompt="你是一名擅长形式逻辑与分布式系统排障的专家。请严密验证每种可能并输出精确 JSON。",
    turns=(
        TurnSpec(
            turn_id="diagnose_faults",
            user_prompt=(
                "推理引擎有五个子系统探针：A、B、C、D、E。已知其中恰好有 2 个子系统发生故障，"
                "其余 3 个正常。规则如下：\n"
                "- 正常的探针发出的陈述必然为真；\n"
                "- 故障的探针发出的陈述必然为假。\n\n"
                "五个探针的陈述如下：\n"
                "- A 说：「B 和 C 之中恰好有一个故障。」\n"
                "- B 说：「A 和 D 之中至少有一个故障。」\n"
                "- C 说：「E 有故障，且 A 正常。」\n"
                "- D 说：「C 正常，或者 B 正常。」\n"
                "- E 说：「C 有故障，且 D 正常。」\n\n"
                "此外，子系统之间存在单向调用依赖（`X -> Y` 表示 Y 依赖 X；若 X 故障或受波及，则 Y 受波及；反向不传播）：\n"
                "`C -> B`，`B -> D`，`D -> A`（E 与其他节点无边相连）。\n\n"
                "请先唯一确定故障节点，再判断哪些【正常】节点会直接或间接受到故障波及，输出单个 ```json 代码块：\n"
                "- `faulty` (list[str]): 发生故障的两个节点，按字母升序排列。\n"
                "- `impacted_healthy` (list[str]): 自身正常但被上游故障直接或间接波及的节点，按字母升序排列。\n"
                "- `unaffected_healthy` (list[str]): 自身正常且未受波及的节点，按字母升序排列。\n"
                "- `healthy_count` (int): 正常节点总数。\n"
            ),
            max_tokens=1024,
            expected_json={
                "faulty": ["B", "E"],
                "impacted_healthy": ["A", "D"],
                "unaffected_healthy": ["C"],
                "healthy_count": 3,
            },
        ),
    ),
    tags=("core", "zh_reasoning"),
)

ZH_LOGIC_BUDGET_INVARIANT = TaskSpec(
    id="zh_logic_budget_invariant_math",
    domain="zh_reasoning",
    title="中文显存预算与多轮前缀利用率精确推导",
    description="Multi-step Chinese engineering arithmetic over VRAM hot-expert budget and prefix reuse definitions.",
    system_prompt="你是一名推理性能工程师。请按题目给出的精确口径分步计算，不要四舍五入中间项，最后输出精确 JSON。",
    turns=(
        TurnSpec(
            turn_id="compute_budget_and_reuse",
            user_prompt=(
                "一台 8 GiB 笔记本显卡正在评估本地 MoE 推理部署方案，已知以下固定参数：\n"
                "1. 显存总容量为 `8192 MiB`。\n"
                "2. 固定桌面与驱动预留 `512 MiB`；常驻稠密权重与运行缓冲区共占 `1408 MiB`。\n"
                "3. KV 缓存在 65,536 上下文下按每 8,192 词元占用 `80 MiB` 计算（整数倍无额外开销）。\n"
                "4. 剩余可用显存全部用于常驻热专家槽位，每个热专家槽位固定占用 `45 MiB`（只能放整数个槽位）。\n\n"
                "同时，在一次三轮冻结历史对话测量中记录到如下词元统计：\n"
                "- 第 1 轮（冷启动）：总输入 `4000` 词元，无历史可复用，实际免算 `0` 词元。\n"
                "- 第 2 轮：总输入 `5200` 词元，其中真实可复用历史 `4200` 词元，实际免算 `4158` 词元。\n"
                "- 第 3 轮：总输入 `6800` 词元，其中真实可复用历史 `5800` 词元，实际免算 `5742` 词元。\n"
                "验收口径定义：\n"
                "- 前缀利用率（百分比） = `(Σ实际免算词元 / Σ真实可复用历史词元) * 100`\n"
                "- 整体节省率（百分比） = `(Σ实际免算词元 / Σ所有请求总输入词元) * 100`\n"
                "- 达标条件：前缀利用率 >= 99.0% 且热专家槽位数量 >= 120。\n\n"
                "请计算并输出单个 ```json 代码块：\n"
                "- `kv_budget_mib` (int): 65,536 上下文对应的 KV 显存占用（MiB）。\n"
                "- `expert_pool_mib` (int): 扣除预留、稠密权重和 KV 后可用于热专家的显存（MiB）。\n"
                "- `max_hot_experts` (int): 最多可常驻的热专家槽位整数个数。\n"
                "- `unallocated_vram_mib` (int): 放满整数个热专家后剩余的零头显存（MiB）。\n"
                "- `prefix_utilization_pct` (float): 前缀利用率百分比（保留小数）。\n"
                "- `overall_saving_pct` (float): 整体节省率百分比（精确到 3 位小数）。\n"
                "- `meets_target` (bool): 是否同时满足两项达标条件。\n"
            ),
            max_tokens=1024,
            expected_json={
                "kv_budget_mib": 640,
                "expert_pool_mib": 5632,
                "max_hot_experts": 125,
                "unallocated_vram_mib": 7,
                "prefix_utilization_pct": 99.0,
                "overall_saving_pct": 61.875,
                "meets_target": True,
            },
            json_float_tol=1e-3,
        ),
    ),
    tags=("core", "zh_reasoning"),
)

ZH_REASONING_TASKS: tuple[TaskSpec, ...] = (
    ZH_LOGIC_SCHEDULE,
    ZH_LOGIC_FAULT_DIAGNOSIS,
    ZH_LOGIC_BUDGET_INVARIANT,
)
