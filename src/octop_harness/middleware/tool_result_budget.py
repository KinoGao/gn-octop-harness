"""``ToolResultBudgetMiddleware`` — keep one tool result from owning the context.

Why
---
A single ``web_fetch``, MCP call, ``browser_use`` snapshot or ``execute`` run
can return hundreds of KiB. From that turn onward **every** request resends
those bytes: prompt cache is prefix-keyed, so the cost is paid on each turn
until summarization evicts the message, and summarization itself fires sooner.

``execute`` caps its own output (``max_output_bytes``), and
``MediaOffloadMiddleware`` handles inline base64, but plain-text results from
network and MCP tools went into the conversation whole.

What this does
--------------
``wrap_tool_call`` / ``awrap_tool_call``, after the tool returns: if the textual
result exceeds ``max_tokens``, keep the **head** (command, headers, first rows)
and the **tail** (errors, totals, last lines) of the allowed character budget
and replace the middle with an explicit omission marker naming the dropped
characters and tokens. The head/tail split mirrors what a coding agent reads
first and last; a plain prefix cut hides the failure message that usually sits
at the end.

With ``spill_dir`` set, the untouched text is written to
``{spill_dir}/{readable}-{hash}.txt`` through the workspace backend and the
marker names that path, so the model can ``read_file`` the part it actually
needs instead of guessing. *readable* starts with the LangGraph ``thread_id``
when one is in the run config; *hash* covers the complete thread id, middleware
instance, tool name and ``tool_call_id``, so the same ``tool_call_id`` in two
threads (or two middleware instances) cannot overwrite the other spill.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path, PureWindowsPath
from typing import Any, Literal

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langgraph.config import get_config
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from octop_harness.context_usage import estimate_tokens

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOKENS = 25_000
# Keep 60% of the budget from the front, 40% from the back.
HEAD_SHARE = 0.6
# A char budget derived from a token estimate lands slightly over budget after
# re-estimating, so shave a few percent before slicing.
_BUDGET_SAFETY = 0.97

_OMISSION_TEMPLATE = (
    "\n\n... [{omitted_chars} characters, ~{omitted_tokens} tokens omitted{spill}]: "
    "output truncated by the harness; re-run with a narrower command, or "
    "{reread} ...\n\n"
)
# Fallback for budgets too small for the full marker. It still names the
# omission, so a tight budget cannot silently pass off a cut result as whole.
_COMPACT_OMISSION_TEMPLATE = "\n[... {omitted_chars} chars, ~{omitted_tokens} tokens omitted{spill} ...]\n"
# Last marker tried before a hard cut. It never names a spill path, so trimming
# it can never leave a half-written path that does not exist.
_MINIMAL_MARKER = "\n[... omitted ...]\n"
# Summary for a run of zero-budget text blocks; the spill suffix is only
# appended when the complete path fits in the reserved budget.
_SUMMARY_TEMPLATE = "\n[... {blocks} blocks, ~{tokens} tokens omitted{spill} ...]\n"
# Spill names keep a readable prefix plus a hash of the complete identity, so a
# long tool name cannot truncate the call id away.
_SPILL_HASH_CHARS = 12
_SPILL_READABLE_CHARS = 48


def validate_spill_dir(value: str) -> str:
    """Validate and normalize a workspace-relative spill directory, or ``""``."""
    if not isinstance(value, str):
        raise ValueError(f"tool_result_spill_dir must be a string, got {type(value).__name__}")
    raw = value.strip()
    if not raw:
        return ""
    normalized = raw.replace("\\", "/")
    if normalized.startswith(("/", "~")) or (len(normalized) >= 2 and normalized[1] == ":"):
        raise ValueError(f"tool_result_spill_dir must be a workspace-relative subpath, got {value!r}")
    if Path(raw).is_absolute() or PureWindowsPath(raw).is_absolute():
        raise ValueError(f"tool_result_spill_dir must be a workspace-relative subpath, got {value!r}")
    parts = [part for part in normalized.split("/") if part]
    if not parts or any(part in {".", ".."} for part in parts):
        raise ValueError(f"tool_result_spill_dir must not contain '.' or '..' traversal, got {value!r}")
    return "/".join(parts)


class ToolResultBudgetMiddleware(AgentMiddleware[Any, Any]):
    """Truncate oversized textual tool results to a token budget.

    Args:
        max_tokens: Per-result budget. ``<= 0`` disables truncation.
        spill_dir: Workspace-relative directory for the full text, or ``""``
            to drop the omitted middle without spilling it.
        workspace: Backend used to write spilled output. ``None`` disables
            spilling even when *spill_dir* is set.
    """

    def __init__(
        self,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        spill_dir: str = "",
        workspace: Any | None = None,
    ) -> None:
        super().__init__()
        self._max_tokens = max_tokens
        self._spill_dir = validate_spill_dir(spill_dir)
        self._workspace = workspace
        # Part of every spill identity (and the readable prefix when the run
        # has no thread_id), so two middleware instances never share a path.
        self._spill_instance = f"m{uuid.uuid4().hex[:10]}"

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        return self._apply(request, handler(request))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        return await self._aapply(request, await handler(request))

    def _apply(
        self,
        request: ToolCallRequest,
        result: Any,
    ) -> ToolMessage | Command[Any]:
        if self._max_tokens <= 0:
            return result  # type: ignore[no-any-return]
        if isinstance(result, Command):
            return self._apply_command(request, result)
        if not isinstance(result, ToolMessage):
            return result  # type: ignore[no-any-return]
        return self._apply_message(request, result)

    async def _aapply(
        self,
        request: ToolCallRequest,
        result: Any,
    ) -> ToolMessage | Command[Any]:
        if self._max_tokens <= 0:
            return result  # type: ignore[no-any-return]
        if isinstance(result, Command):
            return await self._aapply_command(request, result)
        if not isinstance(result, ToolMessage):
            return result  # type: ignore[no-any-return]
        return await self._aapply_message(request, result)

    def _apply_command(self, request: ToolCallRequest, result: Command[Any]) -> Command[Any]:
        if result.graph is not None or not isinstance(result.update, dict):
            return result
        raw_messages = result.update.get("messages")
        call_id = str(request.tool_call.get("id") or "")
        if isinstance(raw_messages, ToolMessage):
            updated = self._apply_message(request, raw_messages)
            if updated is raw_messages:
                return result
            return Command(
                update={**result.update, "messages": updated},
                goto=result.goto,
                resume=result.resume,
                graph=result.graph,
            )
        if not isinstance(raw_messages, list):
            return result
        new_messages = list(raw_messages)
        changed = False
        for idx in range(len(new_messages) - 1, -1, -1):
            msg = new_messages[idx]
            if isinstance(msg, ToolMessage) and (not call_id or msg.tool_call_id == call_id):
                updated = self._apply_message(request, msg)
                if updated is not msg:
                    new_messages[idx] = updated
                    changed = True
                break
        if not changed:
            return result
        return Command(
            update={**result.update, "messages": new_messages},
            goto=result.goto,
            resume=result.resume,
            graph=result.graph,
        )

    async def _aapply_command(self, request: ToolCallRequest, result: Command[Any]) -> Command[Any]:
        if result.graph is not None or not isinstance(result.update, dict):
            return result
        raw_messages = result.update.get("messages")
        call_id = str(request.tool_call.get("id") or "")
        if isinstance(raw_messages, ToolMessage):
            updated = await self._aapply_message(request, raw_messages)
            if updated is raw_messages:
                return result
            return Command(
                update={**result.update, "messages": updated},
                goto=result.goto,
                resume=result.resume,
                graph=result.graph,
            )
        if not isinstance(raw_messages, list):
            return result
        new_messages = list(raw_messages)
        changed = False
        for idx in range(len(new_messages) - 1, -1, -1):
            msg = new_messages[idx]
            if isinstance(msg, ToolMessage) and (not call_id or msg.tool_call_id == call_id):
                updated = await self._aapply_message(request, msg)
                if updated is not msg:
                    new_messages[idx] = updated
                    changed = True
                break
        if not changed:
            return result
        return Command(
            update={**result.update, "messages": new_messages},
            goto=result.goto,
            resume=result.resume,
            graph=result.graph,
        )

    def _apply_message(self, request: ToolCallRequest, result: ToolMessage) -> ToolMessage:
        content: Any = result.content
        tool_call = request.tool_call
        tool_name = str(tool_call.get("name") or "tool")
        call_id = str(tool_call.get("id") or "")
        if isinstance(content, str):
            original_tokens = estimate_tokens(content)
            if original_tokens <= self._max_tokens:
                return result
            spill_path = self._spill(content, tool_name=tool_name, call_id=call_id)
            truncated = self._truncate_and_log(
                content,
                tool_name=tool_name,
                original_tokens=original_tokens,
                max_tokens=self._max_tokens,
                spill_path=spill_path,
            )
            return result.model_copy(update={"content": truncated})
        if isinstance(content, list):
            plan, zero, planned_spill, reserve = self._list_plan(content, tool_name=tool_name, call_id=call_id)
            if not plan:
                return result
            new_content = list(content)
            active = [entry for entry in plan if entry[3] > 0]
            for part_idx, (idx, text, original_tokens, block_budget) in enumerate(active):
                suffix = f"-part{part_idx}" if len(active) > 1 else ""
                spill_path = self._spill(text, tool_name=tool_name, call_id=call_id, suffix=suffix)
                truncated = self._truncate_and_log(
                    text,
                    tool_name=tool_name,
                    original_tokens=original_tokens,
                    max_tokens=block_budget,
                    spill_path=spill_path,
                )
                block = new_content[idx]
                new_content[idx] = {**block, "text": truncated} if isinstance(block, dict) else truncated
            if zero:
                merged = "\n\n".join(text for _, text, _ in zero)
                spill_path = (
                    self._spill(merged, tool_name=tool_name, call_id=call_id, suffix="-omitted")
                    if planned_spill is not None
                    else None
                )
                self._apply_zero_blocks(new_content, zero, spill_path, reserve)
            return result.model_copy(update={"content": new_content})
        return result

    async def _aapply_message(self, request: ToolCallRequest, result: ToolMessage) -> ToolMessage:
        content: Any = result.content
        tool_call = request.tool_call
        tool_name = str(tool_call.get("name") or "tool")
        call_id = str(tool_call.get("id") or "")
        if isinstance(content, str):
            original_tokens = estimate_tokens(content)
            if original_tokens <= self._max_tokens:
                return result
            spill_path = await self._aspill(content, tool_name=tool_name, call_id=call_id)
            truncated = self._truncate_and_log(
                content,
                tool_name=tool_name,
                original_tokens=original_tokens,
                max_tokens=self._max_tokens,
                spill_path=spill_path,
            )
            return result.model_copy(update={"content": truncated})
        if isinstance(content, list):
            plan, zero, planned_spill, reserve = self._list_plan(content, tool_name=tool_name, call_id=call_id)
            if not plan:
                return result
            new_content = list(content)
            active = [entry for entry in plan if entry[3] > 0]
            for part_idx, (idx, text, original_tokens, block_budget) in enumerate(active):
                suffix = f"-part{part_idx}" if len(active) > 1 else ""
                spill_path = await self._aspill(text, tool_name=tool_name, call_id=call_id, suffix=suffix)
                truncated = self._truncate_and_log(
                    text,
                    tool_name=tool_name,
                    original_tokens=original_tokens,
                    max_tokens=block_budget,
                    spill_path=spill_path,
                )
                block = new_content[idx]
                new_content[idx] = {**block, "text": truncated} if isinstance(block, dict) else truncated
            if zero:
                merged = "\n\n".join(text for _, text, _ in zero)
                spill_path = (
                    await self._aspill(merged, tool_name=tool_name, call_id=call_id, suffix="-omitted")
                    if planned_spill is not None
                    else None
                )
                self._apply_zero_blocks(new_content, zero, spill_path, reserve)
            return result.model_copy(update={"content": new_content})
        return result

    @staticmethod
    def _truncate_and_log(
        text: str,
        *,
        tool_name: str,
        original_tokens: int,
        max_tokens: int,
        spill_path: str | None,
    ) -> str:
        budget_chars = int(len(text) * max_tokens * _BUDGET_SAFETY / original_tokens)
        truncated = _truncate_head_tail(
            text,
            max_tokens=max_tokens,
            original_tokens=original_tokens,
            spill_path=spill_path,
            budget_chars=budget_chars,
        )
        logger.info(
            "Truncated %s result: %d -> ~%d tokens (spill=%s)",
            tool_name,
            original_tokens,
            estimate_tokens(truncated),
            spill_path or "-",
        )
        return truncated

    def _list_plan(
        self,
        content: list[Any],
        *,
        tool_name: str,
        call_id: str,
    ) -> tuple[list[tuple[int, str, int, int]], list[tuple[int, str, int]], str | None, int]:
        """Plan list truncation, reserving tokens for a zero-budget summary marker.

        Returns ``(plan, zero_budget_blocks, planned_spill_path, reserved_tokens)``.
        The reservation shrinks the budget handed to the per-block allocation, so
        the summary marker plus the truncated blocks still fit ``max_tokens``.
        """
        planned_spill = (
            self._spill_path(tool_name=tool_name, call_id=call_id, suffix="-omitted")
            if self._spill_dir and self._workspace is not None
            else None
        )
        plan = _plan_list_truncation(content, self._max_tokens)
        zero = [(idx, text, tok) for idx, text, tok, budget in plan if budget <= 0]
        if not zero:
            return plan, [], None, 0
        reserve = 0
        for _ in range(4):
            marker = _summary_marker(len(zero), sum(tok for _, _, tok in zero), planned_spill, self._max_tokens)
            needed = estimate_tokens(marker)
            if needed <= reserve:
                break
            reserve = min(needed, self._max_tokens)
            plan = _plan_list_truncation(content, self._max_tokens - reserve)
            zero = [(idx, text, tok) for idx, text, tok, budget in plan if budget <= 0]
        return plan, zero, planned_spill, reserve

    @staticmethod
    def _apply_zero_blocks(
        new_content: list[Any],
        zero: list[tuple[int, str, int]],
        spill_path: str | None,
        reserve: int,
    ) -> None:
        """Clear zero-budget blocks, keeping one short summary marker in the first."""
        marker = _summary_marker(len(zero), sum(tok for _, _, tok in zero), spill_path, reserve)
        carrier = zero[0][0]
        for idx, _, _ in zero:
            block = new_content[idx]
            text = marker if idx == carrier else ""
            new_content[idx] = {**block, "text": text} if isinstance(block, dict) else text

    def _spill_thread_id(self) -> str:
        """Raw LangGraph thread id for this run, or ``""`` outside a run context."""
        try:
            config = get_config()
        except RuntimeError:  # called outside a runnable context (e.g. direct unit call)
            return ""
        configurable = config.get("configurable")
        if isinstance(configurable, Mapping):
            thread_id = configurable.get("thread_id")
            if thread_id is not None:
                return str(thread_id)
        return ""

    def _spill_path(self, *, tool_name: str, call_id: str, suffix: str = "") -> str:
        thread_id = self._spill_thread_id()
        # Hash the complete identity: sanitizing different thread ids (or tool
        # names) can produce the same readable prefix, and the prefix is capped
        # so a long tool name cannot push the call id off the end.
        identity = json.dumps([thread_id, self._spill_instance, tool_name, call_id, suffix])
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:_SPILL_HASH_CHARS]
        scope = f"t{thread_id}" if thread_id else self._spill_instance
        raw = f"{scope}-{tool_name}-{call_id}" if call_id else f"{scope}-{tool_name}"
        readable = _safe_stem(f"{raw}{suffix}")[:_SPILL_READABLE_CHARS].strip("-._")
        return f"{self._spill_dir}/{readable or 'tool-output'}-{digest}.txt"

    def _spill(self, text: str, *, tool_name: str, call_id: str, suffix: str = "") -> str | None:
        """Persist the full result and return its workspace path, or ``None``."""
        if not self._spill_dir or self._workspace is None:
            return None
        path = self._spill_path(tool_name=tool_name, call_id=call_id, suffix=suffix)
        try:
            self._workspace.write_text(path, text, force=True)
        except Exception:  # spilling must never fail a tool call
            logger.warning("Could not spill tool output to %s", path, exc_info=True)
            return None
        return path

    async def _aspill(self, text: str, *, tool_name: str, call_id: str, suffix: str = "") -> str | None:
        """Persist the full result asynchronously and return its workspace path, or ``None``."""
        if not self._spill_dir or self._workspace is None:
            return None
        path = self._spill_path(tool_name=tool_name, call_id=call_id, suffix=suffix)
        try:
            awrite = getattr(self._workspace, "awrite_text", None)
            if callable(awrite):
                await awrite(path, text, force=True)
            else:
                await asyncio.to_thread(self._workspace.write_text, path, text, force=True)
        except Exception:  # spilling must never fail a tool call
            logger.warning("Could not spill tool output to %s", path, exc_info=True)
            return None
        return path


def _plan_list_truncation(content: list[Any], max_tokens: int) -> list[tuple[int, str, int, int]]:
    """Return ``(index, text, original_tokens, block_budget)`` for text blocks to cut.

    The budget is allocated from the **total** text payload, not per block:
    blocks no larger than an equal share stay whole, and the rest split what is
    left in proportion to their size. The allocations sum to at most
    *max_tokens*, so keeping every block under a per-block fair share can never
    let the list as a whole exceed the budget.
    """
    entries: list[tuple[int, str, int]] = []
    for idx, block in enumerate(content):
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
            text = block["text"]
            entries.append((idx, text, estimate_tokens(text)))
        elif isinstance(block, str):
            entries.append((idx, block, estimate_tokens(block)))
    if not entries:
        return []
    total_tokens = sum(tok for _, _, tok in entries)
    if total_tokens <= max_tokens:
        return []
    fair_share = max_tokens / len(entries)
    small = [(idx, text, tok) for idx, text, tok in entries if tok <= fair_share]
    large = [(idx, text, tok) for idx, text, tok in entries if tok > fair_share]
    kept_tokens = sum(tok for _, _, tok in small)
    # Never negative: every small block is at most an equal share; ``large`` is
    # non-empty because the integer total exceeds ``max_tokens``.
    remaining = max_tokens - kept_tokens
    large_total = sum(tok for _, _, tok in large)
    raw = [remaining * tok / large_total for _, _, tok in large]
    allocations = [int(value) for value in raw]
    leftover = remaining - sum(allocations)
    # Give the integer remainder to the largest fractional parts; ``sorted`` is
    # stable, so ties follow content order.
    order = sorted(range(len(large)), key=lambda i: raw[i] - allocations[i], reverse=True)
    for i in order[:leftover]:
        allocations[i] += 1
    plan: list[tuple[int, str, int, int]] = []
    for (idx, text, tok), allocation in zip(large, allocations, strict=True):
        if tok <= allocation:
            continue  # budget covers it whole; leave the block untouched
        plan.append((idx, text, tok, allocation))
    return plan


def _summary_marker(blocks: int, tokens: int, spill_path: str | None, limit: int) -> str:
    """Short marker for zero-budget text blocks that fits *limit* tokens.

    Variants either carry the complete *spill_path* or omit it; the path is
    never truncated. ``""`` is returned only when *limit* is not positive.
    """
    if limit <= 0:
        return ""
    candidates: list[str] = []
    if spill_path:
        candidates.append(_SUMMARY_TEMPLATE.format(blocks=blocks, tokens=tokens, spill=f"; spill: {spill_path}"))
    candidates.append(_SUMMARY_TEMPLATE.format(blocks=blocks, tokens=tokens, spill=""))
    candidates.append(_MINIMAL_MARKER)
    candidates.append("...")
    for candidate in candidates:
        if estimate_tokens(candidate) <= limit:
            return candidate
    return ""


def _truncate_head_tail(
    text: str,
    *,
    max_tokens: int,
    original_tokens: int,
    spill_path: str | None,
    budget_chars: int | None = None,
) -> str:
    """Keep the head and tail of *text* under *max_tokens*, marker in the middle.

    The first slice is a proportional guess; the omission marker itself costs
    tokens, so shrink and retry until the estimate fits. Marker variants that
    name a spill path are used only when they fit whole, so a truncated result
    never points at a partial (nonexistent) path; the final hard trim is applied
    to the path-free minimal marker.
    """
    if max_tokens <= 0:
        return ""
    if budget_chars is None:
        budget_chars = int(len(text) * max_tokens * _BUDGET_SAFETY / original_tokens)
    budget_chars = max(budget_chars, 0)
    candidate = ""
    for style in ("full", "compact", "minimal"):
        trial_chars = budget_chars
        while True:
            candidate = _assemble(text, trial_chars, original_tokens, spill_path, style=style)
            if estimate_tokens(candidate) <= max_tokens or trial_chars == 0:
                break
            trial_chars = int(trial_chars * 0.85)
        if estimate_tokens(candidate) <= max_tokens:
            return candidate
    return _hard_trim(candidate, max_tokens)


def _hard_trim(text: str, max_tokens: int) -> str:
    """Last-resort character cut so the estimate can never exceed *max_tokens*.

    Callers pass path-free text (the minimal marker), so the cut cannot expose a
    partial spill path.
    """
    if max_tokens <= 0 or not text:
        return ""
    estimate = estimate_tokens(text)
    if estimate <= max_tokens:
        return text
    keep = int(len(text) * max_tokens / estimate)
    while keep > 0 and estimate_tokens(text[:keep]) > max_tokens:
        keep = int(keep * 0.8)
    return text[:keep]


def _assemble(
    text: str,
    budget_chars: int,
    original_tokens: int,
    spill_path: str | None,
    *,
    style: Literal["full", "compact", "minimal"] = "full",
) -> str:
    """Slice *text* into head + marker + tail for the given character budget."""
    head_chars = int(budget_chars * HEAD_SHARE)
    tail_chars = budget_chars - head_chars
    head = text[:head_chars]
    tail = text[len(text) - tail_chars :] if tail_chars else ""
    omitted_chars = max(0, len(text) - len(head) - len(tail))
    omitted_tokens = max(1, original_tokens - estimate_tokens(head) - estimate_tokens(tail))
    if style == "full":
        spill = f"; full output: {spill_path} (use read_file)" if spill_path else ""
        reread = f"read_file {spill_path}" if spill_path else "ask again with a smaller range"
        marker = _OMISSION_TEMPLATE.format(
            omitted_chars=omitted_chars,
            omitted_tokens=omitted_tokens,
            spill=spill,
            reread=reread,
        )
    elif style == "compact":
        spill = f" -> {spill_path}" if spill_path else ""
        marker = _COMPACT_OMISSION_TEMPLATE.format(
            omitted_chars=omitted_chars,
            omitted_tokens=omitted_tokens,
            spill=spill,
        )
    else:
        marker = _MINIMAL_MARKER
    return f"{head}{marker}{tail}"


def _safe_stem(raw: str) -> str:
    """Filesystem-safe stem for a spilled result."""
    cleaned = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in raw)
    return cleaned.strip("-.")[:80] or "tool-output"


__all__ = ["DEFAULT_MAX_TOKENS", "HEAD_SHARE", "ToolResultBudgetMiddleware", "validate_spill_dir"]
