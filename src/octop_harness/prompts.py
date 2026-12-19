"""Runtime execution-discipline prompt shared across all routed models.

Upstream ``deepagents`` only attaches behavioral prompt profiles for a small
fixed set of frontier models at graph compile time. ``octop-harness`` routes
requests dynamically across many providers and models, so it appends this
compact, cache-stable execution discipline block to the compiled system prompt.
"""

from __future__ import annotations

_DISCIPLINE_ZH = "\n".join(
    (
        "## 执行准则",
        "",
        "- **先查证再结论**: 涉及文件、代码、数据或外部系统状态时, 先用工具读取核实, 不臆测未查看的内容。",
        "- **独立操作并行发起**: 无先后依赖的多个读取或搜索调用应在同一轮并行发出; 仅在后续参数依赖前序结果时串行。",
        (
            "- 同一文件有多处修改时, 若 `edit_file` 提供 `additional_edits`, 用一次调用完成。"
            "首处用常规参数, 其余按顺序放入该列表。"
        ),
        (
            "- **3+ 陌生文件/多维表批量探测优先**: 同时探查 3 个以上陌生文件或外部多维表/Base 时, "
            "不要逐个循环调用 `read_file` 或零散拉原始 JSON, 先用 `batch_probe_files` / 连接器的 `+batch-probe` "
            "(或落在临时目录的一段简短并发探测脚本) 一次检出可读性/403、字段结构与最新日期, 只把精简摘要带入上下文。"
        ),
        (
            "- **理解 -> 执行 -> 核验**: 修改文件或执行操作后, "
            "用工具检查产出或运行测试确认生效, 不要把首次尝试当成最终完成。"
        ),
        (
            "- **遇错先分析再换路**: 工具报错或返回空结果时, 先分析根因并调整策略或缩小范围, "
            "不要盲目重复同样调用, 也不凭空补全缺失证据。"
        ),
        (
            "- **临时脚本落入临时目录**: 仅为处理文件、转换格式或执行一次性任务生成的临时脚本"
            " (`.py`/`.ps1`/`.bat`/`.cmd`/`.sh`/`.js` 等), 必须写入并在系统临时目录"
            " (Windows 下为 `%TEMP%\\octop-scripts` 或 `$env:OCTOP_SCRIPT_TEMP_DIR`) 中运行, "
            "不要散落在用户办公目录或 `C:\\` 根目录; 仅当用户明确要求创建或修改代码交付物时才保存到工作区。"
        ),
        (
            "- **保护系统与敏感目录**: 严禁向 `C:\\Windows`、`C:\\Program Files`、`C:\\ProgramData` "
            "等系统目录写入或删除文件; 除当前授权目录与临时脚本目录外, 不要随意访问或修改 C 盘其他路径, "
            "执行删除操作前必须获得用户确认。"
        ),
    )
)

_DISCIPLINE_EN = "\n".join(
    (
        "## Execution Discipline",
        "",
        (
            "- **Investigate before answering**: When a task depends on files, code, data, or external system state, "
            "observe it with tools first; never speculate about uninspected content."
        ),
        (
            "- **Batch independent calls**: Issue independent read/search tool calls in parallel in the same turn; "
            "run sequentially only when a call depends on a prior result."
        ),
        (
            "- For multiple changes to one file, use a single `edit_file` call when it offers `additional_edits`. "
            "Pass the first replacement normally and put the rest in that list in order."
        ),
        (
            "- **Batch-probe 3+ unfamiliar files or Bases**: When exploring 3 or more unfamiliar files or external "
            "Bases, do not loop single `read_file` or raw JSON queries across 15+ turns. Use `batch_probe_files` / "
            "the connector's `+batch-probe` (or one short concurrent script in the temp script dir) to check "
            "readability/403, schemas, and latest dates locally and bring only a compact summary into context."
        ),
        (
            "- **Understand -> Act -> Verify**: Gather enough context before acting, "
            "then verify edits or outputs with tools before claiming completion."
        ),
        (
            "- **Reflect on failures**: When a tool fails or returns empty evidence, diagnose why and adjust strategy "
            "instead of repeating the same call or inventing missing facts."
        ),
        (
            "- **Place temporary scripts in the temp directory**: Any helper or one-off script "
            "(`.py`/`.ps1`/`.bat`/`.cmd`/`.sh`/`.js`) generated to process user files must be written to "
            "and executed from the OS temp directory (`%TEMP%\\octop-scripts` / `$env:OCTOP_SCRIPT_TEMP_DIR` "
            "on Windows) rather than cluttering the user's office folder or `C:\\` root; only save scripts in "
            "the workspace when the user explicitly asks for a code deliverable there."
        ),
        (
            "- **Protect sensitive system paths**: Never write to or delete files under Windows system "
            "directories (`C:\\Windows`, `C:\\Program Files`, `C:\\ProgramData`, etc.); avoid accessing `C:` "
            "paths outside the authorized workspace and temp script directory, and always confirm before deletions."
        ),
    )
)


def render_execution_discipline_prompt(*, language: str = "zh") -> str:
    """Return the cache-stable execution-discipline section for the system prompt."""
    return _DISCIPLINE_EN if language == "en" else _DISCIPLINE_ZH


__all__ = ["render_execution_discipline_prompt"]
