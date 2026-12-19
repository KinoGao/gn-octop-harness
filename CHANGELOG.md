# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.11+gn.11] - 2026-12-19

### 修复

- 修复 Windows PowerShell 执行带引号的 Python 或其他可执行文件路径时缺少调用运算符的问题。

## [1.0.11+gn.10] - 2026-12-19

### 修复

- 修复默认子任务在关闭自动加载时绕过 MCP 连接器筛选的问题。
- 修复子任务只读连接器的成功回读无法传递给父任务验收的问题。
- 加固 Windows 执行环境、文件探测、工具权限与多步任务验证。

### 新增

- `edit_file` 支持 `additional_edits`，按顺序校验同一文件的多处替换，全部匹配后一次写入。
- 批量探测与运行时韧性加固（`1.0.11+gn.7`）：
  - 新增内置只读工具 `batch_probe_files`（Ask/Plan 模式可用且决策中间件常驻保留）：基于 `BackendWorkspace` 并发探测最多 30 个陌生文件（CSV/TSV/XLSX/JSON/JSONL/Markdown/文本等），本地提取可读性/权限错误、表头/字段结构、行数与最新日期范围，只返回精简摘要表，避免 15~20 轮循环读文件塞爆上下文。
  - 执行准则新增「3+ 陌生文件/多维表批量探测优先」引导。
  - `resolve_local_execute_env` 在宿主机继承环境下默认注入 `PYTHONUTF8=1` 与 `PYTHONIOENCODING=utf-8`，避免中文 Windows（CP936）下临时 Python 脚本输出崩溃。
  - `McpToolErrorMiddleware` 软化 `TimeoutError` / `ConnectionError` / `httpx.HTTPError` 等瞬时网络与超时异常为可恢复的 `ToolMessage(status="error")`，不再直接打崩整轮对话。
- Windows 桌面办公安全增强（`1.0.11+gn.6`）：
  - `HarnessLocalShellBackend` 与插件依赖安装在 Windows 下透传 `CREATE_NO_WINDOW`，消除后台执行命令时的控制台黑框弹窗。
  - `resolve_local_execute_env` 自动注入 `OCTOP_SCRIPT_TEMP_DIR`（`%TEMP%\octop-scripts`）并在执行前确保目录存在；执行准则提示词要求所有临时处理脚本写入并在系统临时目录中运行。
  - 新增 `WindowsCDriveGuardian` 并默认开启 `ToolGuardPolicy(mode="require_approval")`：写/删 `C:\Windows`、`C:\Program Files`、`C:\ProgramData` 等系统目录直接硬拦截；除当前授权工作区与 `%TEMP%\octop-scripts` 外涉及 C 盘路径的命令统一触发审批卡片；补全 PowerShell/Windows 删除及高危规则与 `delete` 文件删除工具确认。
- 新增可选中间件 `HashlineEditMiddleware`（默认关闭）：`read_file` 在行号旁附带 3 位十六进制内容哈希，编辑时以哈希锚定目标行，文件在读取后被改动则拒绝应用，避免按过期行号误改。
- 默认安装 `TaskReliabilityMiddleware` 与 `task_checkpoint`：按会话保存目标、阻塞和下一步，压缩或从持久 checkpoint 重建后恢复提示；完成标记校验本轮真实、写后验收证据。限制相同失败调用，不自动重放结果不确定的写操作；提供六场景离线运行时契约评测。
- 导出 `SnapshotSqliteSaver`：运行检查点仅在内存中处理，每次写入等待宿主持久化确认，支持从宿主快照恢复及连接可用性检查。

### 修复

- Windows 本地执行工具使用系统 Windows PowerShell，按实际执行器提供命令、Python 路径和临时目录说明，修复虚拟根目录、含空格和单引号的工作目录及中文输出。
- 子任务沿用工作区命令说明，默认子任务也只继承本轮选中的只读连接器。主助手可引用本轮子任务成功回读的结果。
- 恢复旧会话时兼容缺少验证标记和指纹的工具记录，完成任务前仍需重新核验。
- 专家团的异步派工按每条消息传递请求上下文，避免首次派工的定时任务权限影响后续手动对话。
- 专家团主持人汇总成员回报时区分成员结果与主持人独立核验，避免把派工回执和成员工具编号当作完成凭证。
- 兼容旧版 SkillHub 工作流缺失名称与描述、双引号描述后接缩进文本的技能清单，让技能目录和运行时读取相同的元数据，保留原始文件。
- 多步任务的进度、工具观察和待办提示移至本次工具结果之后，后续模型请求可复用先前工具结果的缓存前缀。
- `batch_probe_files` 对目录发现和每个读取目标执行文件权限与禁用技能检查，覆盖虚拟路径、宿主路径和兼容回退；需审批的读取在获准前不启动下载。补全只读元数据和结果状态，空批次、解析失败、部分失败及截断后的失败摘要不再充当成功验收证据。
- Windows 命令首行注释不再跳过后续命令检查；文件 `base_dir` 和命令 `cwd` 在安全检查前解析，防止相对路径绕过系统目录保护。
- 哈希锚定编辑纳入可靠性台账与异常软化，写入后不再接受编辑前的读取作为完成证据；MCP HTTP 401、403、429（含嵌套异常组）保留授权、权限和限流分类，新用户回合可以在处理阻塞后继续，网络超时仍保留不确定写入保护。
- 工具结果预算按整条结果的总量分配：多个文本块各自低于均分也不会让整体超预算；极小或零预算不再原样放行超限结果，而是保留紧凑省略标记或硬截断。spill 文件名加入线程（无线程时用中间件实例）作用域，不同线程的同名 `tool_call_id` 不再互相覆盖。
- 带显式模型的 fork 子代理各自持有 `compact_conversation` 工具，并绑定到该子代理自己的摘要实例；手动压缩按子代理模型的上下文窗口判定，不再误用父图预算。
- 召回去重只参考压缩后模型仍可见的旧消息；无法确认可见性时保留命中，避免把本轮应注入的回忆当成重复删掉。
- Ask/Plan 开启只读 MCP 时，工具必须属于本次请求获准的 MCP 集合：新增 `ChatRequest.readonly_mcp_tools` 精确白名单（优先于 `mcp_servers` 服务名前缀），仅带 `read_only` 元数据的非 MCP 工具不再放行。未声明选择时仍保留 MCP 注解（`readOnlyHint`）兼容回退；该回退不校验工具的加载来源。
- grounding 的读取台账按文件系统大小写语义归一化：Windows 默认简单小写折叠（`str.lower`，不会合并 `straße`/`strasse`、`İ`/`i` 这类 Unicode casefold 才相同的文件名），POSIX 保持大小写敏感；`GroundingMiddleware(case_insensitive_paths=...)` 可显式覆盖。
- 关闭 agent 时先等待 aiosqlite worker 退出再关闭连接，避免事件循环关闭后 worker 回传导致 `Event loop is closed`。

## [1.0.11] - 2026-11-17

### 新增

- 托管 ACP 回合可以带上本轮的 MCP 服务器、会话模式和附加提示。YOLO 会切到代理公布的免审批模式，并自动放行未被硬拦截的权限请求。代理拒绝这批 MCP 时，会话改为不带这些工具继续。

### 修复

- Memory 支持活动锁时，checkpoint 的执行、恢复和读写会避开宿主裁剪；取消或提前结束也会等图退出再放锁。直接改图（如分叉）可调用 `HarnessAgent.checkpoint_activity(thread_id)`。
- 最低依赖 octop-memory 1.0.5。定时裁剪跳过 PostgreSQL 共享表；宿主确认线程归属并暂停该线程后，可用离线接口按线程裁剪。SQLite 会把保留边界仍需要的旧消息并入边界 checkpoint，再删掉更早的父链。

## [1.0.10] - 2026-11-15

### 新增

- 每个 agent 可单独配置自动压缩的触发、保留和截断，也可关闭自动触发。`/compact` 和上下文溢出仍可摘要。
- 配置 `managed_runner` 后，该 agent 把每一轮转发给指定 ACP runner，不再进入模型循环。

### 修复

- OpenAI 兼容流式调用只保留最后一个 chunk 的 usage，避免累计 usage 被重复累加。

## [1.0.9] - 2026-11-10

### 新增

- MiniMax（国内站 / 国际站）供应商预设加入 MiniMax-M3 和 MiniMax-M3.1-Flash，上下文 1M，原生多模态。

### 修复

- `/compact` 写入的摘要事件带上 `cutoff_message_id` 和 `created_at_index`，与 deepagents 自动摘要一致：压缩后保留的消息不再带着已被摘要掉的对话所绑定的 Claude 推理块；截止点优先按消息 id 定位，仅在 id 找不到时才回退为「摘要 + 最新消息」。
- 已禁用的 skill 不再出现在系统提示词中；请求级 `skills` 过滤（包括 Ask/Plan 模式的 `skills=[]`）也作用于提示词。此前只拦截文件工具访问，模型仍能看到这些 skill。
- 存储的摘要截止点超出当前消息列表时，回退为「摘要 + 最新消息」，模型不再只看到旧摘要；切片不会从裸工具结果开始。
- 空闲维护时清理旧的 LangGraph checkpoint，默认保留每个线程最近 20 个及恢复依赖，跳过有待处理工作的线程。保留窗口、裁剪前备份及 VACUUM 仍可配置。
- `memory_save(content, topic, kind)` 支持 Fact、Preference、Decision、Task；中英文运行时规则引导当前对话模型直接选择类别，不额外调用分类模型。旧调用默认 Fact；连接不支持 kind 的旧 memory 库时，非 Fact 保存明确提示升级，不静默降级。需先合入并安装 memory 对应 API；保存 Task 不创建提醒，历史事实不变。

### 变更

- 要求 `deepagents>=0.7.35`，随之需要 langchain 1.4.9+、langchain-core 1.7.6+、langgraph 1.2.12+。主 agent 的模型拒答仍作为普通回复返回，不中断本轮；子 agent 拒答时，`task` 结果会说明拒答原因，不再是空字符串。系统提示词中 skill 段落的位置有变化，升级后第一轮提示词缓存会失效一次。
- SQLite checkpoint 裁剪默认只在首次清理前尝试备份，备份保留 7 天。空间不足或备份失败时继续裁剪，标记会阻止重复尝试。`always` 要求每次备份成功后才裁剪，`off` 关闭备份。
- LangGraph checkpoint 默认在调用退出时保存（`OCTOP_CHECKPOINT_DURABILITY=exit`），减少中间步骤的写入。若进程在一轮进行中被强制终止，该轮尚未落盘的消息、工具结果和执行进度会丢失，已产生的外部工具副作用可能仍在。设 `OCTOP_CHECKPOINT_DURABILITY=async` 可恢复按步骤异步保存，也可设为 `sync` 按步骤同步保存。

## [1.0.8] - 2026-11-05

### 新增

- 文件工具接受工作区相对路径。`base_dir` 从文档所在目录解析路径，`execute` 的 `cwd` 只作用于这一条命令。
- 新增腾讯云 TokenHub 供应商预设，并在 TokenHub、Token Plan、企业版 Token Plan 和混元 Token Plan 中加入 HY4 模型。

### 修复

- 每轮模式提示、队友名单和决策短名单放在用户消息之后，系统提示和核心工具列表保持可缓存。以 `[turn note]` 或 `[本轮说明]` 开头的用户消息仍视为用户原文。
- OpenAI 兼容请求去掉内联的 office 和 PDF 文件块，图片保留。
- 召回追加在用户原文和附件之后，以带来源和角色标记的历史引用隔离旧问题和指令；冻结每轮快照，保留已有 checkpoint 的精确重放和请求公共前缀（TencentCloud/Octop#2043）。
- 召回 DEBUG 日志附完整查询长度和 SHA-256 指纹，长查询可检索、对账，无需输出查询原文（TencentCloud/Octop#811）。
- 记忆运行时关闭后，等待已提交的后台采集、提炼和维护任务完成再释放数据库，避免数据库已关闭错误和对话记忆丢失；同时覆盖配置变更前的旧中间件及图构建前的会话提炼（TencentCloud/Octop#484）。

### 变更

- 技能位置提示里 `.octop/skills` 排在最前。同名冲突仍由最后加载的来源覆盖。
- 未打分的决策轮次保持同一份可缓存系统提示和核心工具列表。打分服务不可达时，完整目录留在本轮说明里。

## [1.0.7] - 2026-11-04

### 修复

- 将 octop-memory 最低依赖提高到 1.0.3，确保后台手动文档审核入口可用，并带入长会话分批提炼、游标持久化及未决审计状态修复。
- OpenSandbox 可以创建、删除和移动工作区路径。专家启动、技能卸载和工作区重命名不再因为沙箱没有这些操作而失败。

### 变更

- SearchFree 网页搜索的默认 `search_depth` 从 `advanced` 改为更快的 `basic`，仍可显式选择 `advanced`。

## [1.0.6] - 2026-11-01

### 新增

- 回复和可见思考固定使用配置的语言，并排在工作区记忆之后。

### 修复

- 经 `call_deferred_tool` 调用的可用核心工具会直接执行；已禁用的工具仍然不可用。
- 记忆模型因 temperature 被拒绝时，省略 temperature 再试一次（TencentCloud/Octop#835）。
- 压缩摘要只发送更短的历史；仍然放不下时才用占位内容。
- 只有文件名的 glob 必须带路径。
- LLM HTTP 调用带有显式超时，上游挂起不会一直卡住本轮。

### 变更

- `HttpDecisionClient` 在非 strict 模式下，传输或 HTTP 失败重试后抛出 `DecisionRequestError`，不再返回空结果。
- `desktop` 与 `all` 的 Pillow 下限改为 `>=13.0.0`，避开 12.3.0 及更早版本的图片解码漏洞。

## [1.0.5] - 2026-10-24

### 新增

- 可选网页搜索：you.com、腾讯元宝 SearchPro、DeepSeek Search。
- 新增 `ManagedMCPClient`，支持持久 MCP 会话。
- 刷新腾讯云 HAI 预设，DeepSeek Flash 标为多模态。

### 修复

- MCP 工具失败改为工具错误结果，本轮继续，并保留参数 schema。
- HITL 恢复时保留请求身份、工具选择和语言。
- 决策筛选保留发文件、浏览和截图工具。
- 提前结束 agent 流时关闭内层生成器，避免 ContextVar 报错。
- 修复中文 Windows 下 shell 的 UTF-8 输出被丢弃。

### 变更

- 记忆开关决定 `USER.md` / `MEMORY.md` 只读还是可编辑，并可用 `manual_document_policy` 覆盖。

## [1.0.4] - 2026-10-16

### 新增

- 插件系统支持 channel 类型：插件可注册通道实现及展示元数据，宿主按注册所有权收集；同类型冲突时保留先注册的通道。
- 可选决策模型在主模型开口前筛选技能、工具和队友；决策调用失败时保留完整目录。后续轮次打分时带上最近对话，状态预算溢出时仍保留最新消息。
- `USER.md` 与 `MEMORY.md` 由用户手动维护，文件工具禁止 Agent 写入；首次引导只引导用户填写档案。两份文档每个会话加载一次并复用快照，手动修改对新会话生效。用户说「记住」时通过 `memory_save` 写入 octop-memory，并依赖 `octop-memory>=1.0.2`。
- 记忆写入或晋升后与当前手动文档核对。召回按实际会话快照过滤重复；明确冲突以手动文档为准并转为候选审核，同时提示用户。

### 修复

- 本地 Laya 的 CPU 决策批次可能需要约二十秒，通用十五秒客户端超时会导致反复回退到未变更结果；放宽该超时以便批次完成。

### 变更

- 工作区上下文复用 deepagents 原生 `MemoryMiddleware` 的读取、会话快照、提示词格式和缓存断点。加载器只包裹文件内容，`MEMORY.md` 写保护并入现有 `FilesystemGuardMiddleware`，移除单独的记忆规则模块。
- 模型重试耗尽后抛出异常（`on_failure="error"`），由 checkpoint 与宿主记录失败；沿用原有重试判定、次数与退避。团队任务捕获 SDK 异常并释放任务锁；自动失败通知不进入记忆采集。

## [1.0.3] - 2026-10-14

### 新增

- `MemoryMiddleware.pause_background` 支持宿主按专家暂停并排空后台记忆任务，供备份恢复使用。
- 记忆辅助调用使用独立 SDK 实例控制重试次数与退避；回退时重新计算目标模型参数，不携带首选模型的厂商扩展，避免影响主聊天（TencentCloud/Octop#1360）。
- 记忆辅助调用可配置客户端兜底 `memory_aux_max_tokens`（提炼预算仍走 `memory_extract_max_tokens`），以及 OpenAI 兼容端点的 `memory_aux_extra_body`。显式 `extra_body` 覆盖 `memory_aux_thinking` 生成的同名键。
- OpenAI 兼容模型支持按模型选择 Chat Completions 或 Responses API，并可显式开启受限的 Responses → Chat Completions 回退。

### 修复

- ChatGPT Codex 端点使用无状态流式 Responses 请求，将主系统提示词映射到 instructions，后续系统消息保留为 developer；显式 instructions 原样保留，并保留多轮工具历史；将 langchain-openai 最低版本提高至 1.3.3，避免无状态历史引用未存储条目。
- 减少启动和对话过程中的重复诊断日志，保留需要关注的错误与告警。

## [1.0.2] - 2026-10-09

### 修复

- 将 `deepagents` 下限提高到 `>=0.7.16`，接入上游同路径并行 `edit_file` / `write_file` 防护（langchain-ai/deepagents#6446）。
- 记忆辅助调用可单独配置读取超时。提炼输出预算写入 memory runtime 的 `extraction.max_tokens`（提取器总会自带预算，客户端兜底覆盖不到）。OpenAI 兼容端点在 `auto` 下对 Qwen3 / QwQ / DeepSeek-R / reasoner 默认关闭深度思考（TencentCloud/Octop#1360）。
- 小时增量 vacuum 预算提高到 5000 页，大批删除后的 freelist 可在数小时内回收，而不是数周。

## [1.0.1] - 2026-10-03

### 新增

- PII 可识别大陆手机号与 18 位居民身份证。
- 子树专家支持 `explicit_virtual_paths`，由调用方自行转换虚拟路径。
- 新增讯飞星辰 Token Plan 供应商预设。

### 修复

- 子 Agent 仅在真正重名时告警。
- 模型和路径错误回传给 Agent，不再整轮中止。
- 修复 S3 / Postgres workspace 与 deepagents 0.7 的兼容，文件不再摊平到存储根。
- Docker 每次执行刷新全局环境。
- 流式 thinking / text 块不再导致协议投影崩溃。

### 变更

- 发版时同步检查多语言 README 版本。
### Added

- PII protection detects mainland China mobile numbers (common 13-19
  prefixes, optional ``+86`` / ``0086``) and 18-character resident IDs with
  a known province code, 1900-2099 birth date, and a valid checksum.
  Existing ``pii_strategy`` / ``pii_surfaces`` apply; 15-digit IDs and other
  countries’ numbers are out of scope.
- Optional ``explicit_virtual_paths`` for subtree experts: shell command,
  environment, and stdout are left unparsed; callers convert one virtual
  absolute path through ``virtual_to_native_path``. Default stays off.
- Bundled provider templates: iFlytek Astron MaaS Token Plan preset
  `iflytek-astron-token-plan` (Spark-X2.5 first; Kimi-K2.6 and Qwen3.5/3.6 marked
  image-capable), with an `iflytek.svg` logo.

### Fixed

- Workspace subagent loading no longer logs a spurious ``Duplicate subagent
  name`` warning when the same ``.octop/agents/*.md`` definition is discovered
  through both the legacy ``agents/`` root and the canonical
  ``system_files_path`` root; the warning now only fires for genuine name
  collisions between different files.
- Leftover Windows absolute paths in filesystem tool calls (``D:\\octop-data\\…``)
  are rewritten onto the current storage root when the same suffix exists, and
  still soft-fail to the model when they do not — they no longer abort the turn
  as a generic model-call failure.
- S3 backend resolution always uses the bundled boto3 implementation, which
  speaks deepagents 0.7 (`WriteResult` / `ReadResult` / `ls` / `glob` /
  `grep`). The `deepagents-backends` 0.2 S3 client is no longer preferred —
  it still passes the removed `files_update` keyword and cannot list or read
  under 0.7. Community path-style aliases (`s3_force_path_style` /
  `force_path_style` / `path_style`) map to `addressing_style="path"`.
  Custom endpoints default to SigV4 + path-style, disable optional CRC
  checksums, and fall back ListObjectsV2 → ListObjects / GetObject when the
  store rejects a header or signature flavour.
- Postgres backend specs accept a libpq `connection_string` / `dsn` and drop
  unknown keys instead of raising `TypeError` on `PostgresConfig`.
- Postgres workspace I/O uses a bundled `psycopg` backend that speaks
  deepagents 0.7 (`WriteResult` / `ReadResult` / `ls` / `glob` / `grep`).
  Probe performs a real write→read→delete round-trip; the table is created
  on first use.
- COS / S3 / OSS / OBS / Postgres workspaces no longer flatten files onto
  the storage root. Agent files live under `/.octop/workspaces/<id>/` so
  listing `/` shows workspace folders, then the workspace tree. Host
  paths such as `~/.octop/agents/<id>` are remapped onto that virtual
  folder and are not stored as object keys.
- Docker execution reloads the global environment file even when a same-size edit or atomic replacement preserves its modification timestamp, avoiding stale injected values.
- Streamed content blocks (Anthropic thinking / text, OpenAI Responses) no
  longer crash chunk projection: list-typed ``AIMessageChunk.content`` is
  normalized per block (thinking → reasoning, text → token) instead of raising
  ``TypeError`` in ``ThinkSplitter.feed``. Plain ``str`` content is unchanged.

## [1.0.0] - 2026-09-24

### 新增

- 首个 1.0.0 正式版本发布到 PyPI。

### 变更

- 对齐 Octop：引入 `develop` 集成分支策略；禁止直推 `main`/`develop`；发版后由 `sync-main-to-develop.yml` 同步；新增 `/publish` skill（发版同步 CHANGELOG / README）。



### Fixed

- Built-in tools soft-fail instead of aborting the agent turn: ``web_fetch``
  (non-http(s) / oversized body), ``current_time`` (unknown timezone),
  ``desktop_screenshot`` (capture ``RuntimeError``), ``acp_runner`` (missing
  ``thread_id`` on close/stream), and local ``execute`` (non-positive timeout).
- Filesystem tools: ``Path ... outside root directory`` ``ValueError`` from
  deepagents ``FilesystemBackend`` is softened by ``FilesystemGuardMiddleware``
  (always mounted) into a ``ToolMessage(status="error")`` so ToolNode does not
  abort the agent turn; deny-path rules still apply when permissions are set.
