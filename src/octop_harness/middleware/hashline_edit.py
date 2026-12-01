"""Hash-anchored file reading and editing (Hashline).

Inspired by ``oh-my-pi``'s hash-anchored editing pattern:

* **Read annotation.** ``read_file`` responses gain a compact 3-hex content hash
  beside each line number (``42#a7c  <source>``). Each hash depends only on that
  line's content (ignoring trailing whitespace while preserving indentation), so
  untouched lines keep identical hashes even when other lines are inserted or
  removed.
* **Hash-anchored edits.** ``edit_file`` keeps its standard ``old_string`` /
  ``new_string`` mode unchanged and additionally accepts ``start_anchor`` (and
  optional ``end_anchor`` + ``edit_mode``) referencing ``<line>#<hash>`` anchors
  from ``read_file``.
* **Neighbor-guard shift relocation.** Per-thread snapshots remember each read
  line's adjacent hashes ``(prev_hash, next_hash)``. If earlier edits shift line
  numbers, the middleware deterministically relocates the anchor using the line
  hash and neighbor guard — or fails clearly with fresh annotated context around
  the expected line rather than guessing.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from threading import RLock
from typing import TYPE_CHECKING, Any, Literal

from deepagents.backends.protocol import FileDownloadResponse
from deepagents.middleware.filesystem import EditFileSchema
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import ToolMessage
from langchain_core.messages.tool import ToolCall
from langchain_core.tools import BaseTool
from langgraph.config import get_config
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command
from pydantic import BaseModel, Field

from octop_harness.middleware.filesystem_guard import _path_from_tool_args, _tool_base_name
from octop_harness.middleware.grounding import _normalize_path

if TYPE_CHECKING:
    from deepagents.backends.protocol import BackendProtocol

logger = logging.getLogger(__name__)

HashEditMode = Literal["replace", "insert_after", "insert_before", "delete"]

_HASH_LENGTH = 3
_ANCHOR_RE = re.compile(r"^\s*(\d+)#([0-9a-fA-F]{3})\s*$")
# Matches deepagents' ``format_content_with_line_numbers`` rows (two-space
# gutter separator) as well as legacy tab-separated ``cat -n`` rows.
# Continuation chunks such as ``5.1  ...`` intentionally do not match.
_NUMBERED_ROW_RE = re.compile(r"^(\s*)(\d+)(  |\t)(.*)$")
_VALID_EDIT_MODES: frozenset[str] = frozenset({"replace", "insert_after", "insert_before", "delete"})
_HASHLINE_ARG_KEYS: frozenset[str] = frozenset({"start_anchor", "end_anchor", "edit_mode"})
_MAX_TRACKED_PATHS = 200
_MAX_TRACKED_THREADS = 2048
_DEFAULT_THREAD_KEY = "_default"
_CONTEXT_RADIUS = 4

_HASHLINE_DESCRIPTION_SUFFIX = (
    "\n\nHashline mode (preferred for reliable edits): `read_file` annotates each line as "
    "`<line>#<hash>  <content>`. Instead of repeating large `old_string` blocks, you may pass "
    "`start_anchor` (e.g. `'42#a7c'`), optional `end_anchor` for a multi-line range, "
    "`edit_mode` (`'replace'`, `'insert_after'`, `'insert_before'`, or `'delete'`), and "
    "`new_string`. Standard `old_string`/`new_string` replacement remains supported."
)

type NeighborGuard = tuple[str, str | None, str | None]


class _HashlineEditFileSchema(BaseModel):
    """Extended ``edit_file`` schema advertising optional Hashline anchor arguments."""

    file_path: str = Field(description="Path to the file to edit.")
    old_string: str | None = Field(
        default=None,
        description=(
            "Exact text to find and replace (standard mode). Omit when using `start_anchor` for hash-anchored editing."
        ),
    )
    new_string: str = Field(
        default="",
        description="Replacement or inserted text. May be omitted or empty when `edit_mode='delete'`.",
    )
    replace_all: bool = Field(
        default=False,
        description="Standard mode only: if True, replace every occurrence of `old_string`.",
    )
    start_anchor: str | None = Field(
        default=None,
        description=(
            "Hashline start anchor `<line>#<hash>` copied from `read_file` (e.g. `'12#a7c'`). "
            "When set, edits by hash anchor instead of `old_string`."
        ),
    )
    end_anchor: str | None = Field(
        default=None,
        description="Optional inclusive Hashline end anchor `<line>#<hash>` for multi-line edits.",
    )
    edit_mode: HashEditMode = Field(
        default="replace",
        description=(
            "Hashline operation when `start_anchor` is set: `'replace'` (default), "
            "`'insert_after'`, `'insert_before'`, or `'delete'`."
        ),
    )


class _HashlineEditFileWithBaseDirSchema(_HashlineEditFileSchema):
    """Variant preserving ``FilesystemGuardMiddleware``'s ``base_dir`` argument."""

    base_dir: str | None = Field(
        default=None,
        description=(
            "Absolute directory for a relative path. "
            "Pass the containing directory of a file when following a relative reference inside it. "
            "Omit for an absolute path or a workspace-relative path."
        ),
    )


class _AnchorError(ValueError):
    """Raised when a hash anchor is malformed, stale, or ambiguous."""


@dataclass(frozen=True)
class HashEditOutcome:
    """Result of applying one hash-anchored edit to file text."""

    updated_text: str
    start_line: int
    end_line: int
    relocated: bool
    summary: str
    annotated_context: str


def line_hash(line: str) -> str:
    """Return a stable 3-hex content hash for one source line.

    Trailing whitespace is ignored so CRLF/LF or trailing spaces never break an
    anchor, while leading indentation is preserved so block structure stays
    significant.
    """
    normalized = line.rstrip()
    return hashlib.blake2b(normalized.encode("utf-8"), digest_size=2).hexdigest()[:_HASH_LENGTH]


def parse_anchor(raw: str) -> tuple[int, str]:
    """Parse a ``<line>#<hash>`` anchor into ``(1-based line_num, lower_hash)``."""
    match = _ANCHOR_RE.match(raw)
    if match is None:
        msg = f"Invalid anchor {raw!r}: expected '<line>#<3-hex-hash>' (e.g. '42#a7c')."
        raise _AnchorError(msg)
    line_num = int(match.group(1))
    if line_num < 1:
        msg = f"Invalid anchor {raw!r}: line number must be >= 1."
        raise _AnchorError(msg)
    return line_num, match.group(2).lower()


def format_annotated_slice(
    lines: list[str],
    *,
    start_idx: int,
    end_idx: int,
) -> str:
    """Render 0-based inclusive slice ``lines[start_idx..end_idx]`` with ``<line>#<hash>`` markers."""
    if not lines:
        return "(file is empty)"
    lo = max(0, start_idx)
    hi = min(len(lines) - 1, end_idx)
    if lo > hi:
        return "(no lines in range)"
    width = len(str(hi + 1))
    return "\n".join(f"{idx + 1:>{width}}#{line_hash(lines[idx])}  {lines[idx]}" for idx in range(lo, hi + 1))


def annotate_read_file_output(text: str) -> tuple[str, dict[int, NeighborGuard]]:
    """Annotate numbered ``read_file`` rows with ``<line>#<hash>`` and extract neighbor guards."""
    raw_lines = text.split("\n")
    parsed_rows: list[tuple[int, str, int, str, str] | None] = []
    hashes_by_line: dict[int, str] = {}

    for idx, raw_line in enumerate(raw_lines):
        match = _NUMBERED_ROW_RE.match(raw_line)
        if match is None:
            parsed_rows.append(None)
            continue
        lead, num_str, sep, content = match.groups()
        line_num = int(num_str)
        h = line_hash(content)
        hashes_by_line[line_num] = h
        parsed_rows.append((idx, lead, line_num, sep, content))

    if not hashes_by_line:
        return text, {}

    out_lines = list(raw_lines)
    for row in parsed_rows:
        if row is None:
            continue
        idx, lead, line_num, sep, content = row
        h = hashes_by_line[line_num]
        out_lines[idx] = f"{lead}{line_num}#{h}{sep}{content}"

    guards: dict[int, NeighborGuard] = {}
    for line_num, h in hashes_by_line.items():
        guards[line_num] = (
            h,
            hashes_by_line.get(line_num - 1),
            hashes_by_line.get(line_num + 1),
        )
    return "\n".join(out_lines), guards


def _snapshot_from_lines(lines: list[str]) -> dict[int, NeighborGuard]:
    hashes = [line_hash(line) for line in lines]
    total = len(hashes)
    return {
        idx + 1: (
            hashes[idx],
            hashes[idx - 1] if idx > 0 else None,
            hashes[idx + 1] if idx + 1 < total else None,
        )
        for idx in range(total)
    }


def _neighbor_matches(
    lines: list[str],
    idx: int,
    guard: NeighborGuard,
) -> bool:
    _, prev_h, next_h = guard
    if prev_h is not None and (idx == 0 or line_hash(lines[idx - 1]) != prev_h):
        return False
    return not (next_h is not None and (idx + 1 >= len(lines) or line_hash(lines[idx + 1]) != next_h))


def _resolve_anchor_index(
    lines: list[str],
    raw_anchor: str,
    *,
    snapshot: dict[int, NeighborGuard] | None = None,
) -> tuple[int, bool]:
    """Resolve ``raw_anchor`` to ``(0-based index, was_relocated)`` or raise ``_AnchorError``."""
    expected_line, expected_hash = parse_anchor(raw_anchor)
    expected_idx = expected_line - 1

    if 0 <= expected_idx < len(lines) and line_hash(lines[expected_idx]) == expected_hash:
        return expected_idx, False

    matches = [i for i, line in enumerate(lines) if line_hash(line) == expected_hash]
    guard = snapshot.get(expected_line) if snapshot is not None else None

    if len(matches) > 1 and guard is not None:
        guarded = [i for i in matches if _neighbor_matches(lines, i, guard)]
        if len(guarded) == 1:
            return guarded[0], True

    if len(matches) == 1:
        return matches[0], True

    snippet = format_annotated_slice(
        lines,
        start_idx=expected_idx - _CONTEXT_RADIUS,
        end_idx=expected_idx + _CONTEXT_RADIUS,
    )
    if not matches:
        msg = (
            f"Anchor {raw_anchor!r} did not match line {expected_line} or any line in the current file. "
            f"Current lines around {expected_line}:\n{snippet}"
        )
        raise _AnchorError(msg)

    candidates = ", ".join(f"{i + 1}#{expected_hash}" for i in matches[:8])
    msg = (
        f"Anchor {raw_anchor!r} is ambiguous after file changes (matching lines: {candidates}). "
        f"Re-read or pick a specific anchor from current lines around {expected_line}:\n{snippet}"
    )
    raise _AnchorError(msg)


def _split_preserving_eol(text: str) -> tuple[list[str], str, bool]:
    """Split text into lines while capturing line ending style and trailing newline."""
    if not text:
        return [], "\n", False
    eol = "\r\n" if "\r\n" in text else "\n"
    trailing_newline = text.endswith("\n")
    lines = text.splitlines()
    return lines, eol, trailing_newline


def _join_preserving_eol(lines: list[str], *, eol: str, trailing_newline: bool) -> str:
    if not lines:
        return ""
    body = eol.join(lines)
    return f"{body}{eol}" if trailing_newline else body


def apply_hashline_edit(
    text: str,
    *,
    start_anchor: str,
    end_anchor: str | None = None,
    new_string: str = "",
    edit_mode: HashEditMode = "replace",
    snapshot: dict[int, NeighborGuard] | None = None,
) -> HashEditOutcome:
    """Apply a hash-anchored edit to ``text`` and return the updated content and summary."""
    if edit_mode not in _VALID_EDIT_MODES:
        msg = f"Invalid edit_mode {edit_mode!r}: expected one of {sorted(_VALID_EDIT_MODES)}."
        raise _AnchorError(msg)

    lines, eol, trailing_newline = _split_preserving_eol(text)
    if not lines:
        msg = "Cannot apply a hash-anchored edit to an empty file; use write_file instead."
        raise _AnchorError(msg)

    start_idx, start_relocated = _resolve_anchor_index(lines, start_anchor, snapshot=snapshot)
    if end_anchor is not None and end_anchor.strip():
        end_idx, end_relocated = _resolve_anchor_index(lines, end_anchor, snapshot=snapshot)
    else:
        end_idx, end_relocated = start_idx, False

    if start_idx > end_idx:
        msg = (
            f"Invalid range: start_anchor {start_anchor!r} (resolved line {start_idx + 1}) "
            f"comes after end_anchor {end_anchor!r} (resolved line {end_idx + 1})."
        )
        raise _AnchorError(msg)

    replacement_lines = new_string.splitlines() if new_string != "" else []
    if edit_mode == "replace":
        updated_lines = [*lines[:start_idx], *replacement_lines, *lines[end_idx + 1 :]]
        focus_start = start_idx
        focus_end = start_idx + max(len(replacement_lines) - 1, 0)
        verb = f"Replaced lines {start_idx + 1}-{end_idx + 1}"
    elif edit_mode == "insert_after":
        updated_lines = [*lines[: end_idx + 1], *replacement_lines, *lines[end_idx + 1 :]]
        focus_start = end_idx
        focus_end = end_idx + len(replacement_lines)
        verb = f"Inserted {len(replacement_lines)} line(s) after line {end_idx + 1}"
    elif edit_mode == "insert_before":
        updated_lines = [*lines[:start_idx], *replacement_lines, *lines[start_idx:]]
        focus_start = start_idx
        focus_end = start_idx + len(replacement_lines)
        verb = f"Inserted {len(replacement_lines)} line(s) before line {start_idx + 1}"
    else:  # delete
        updated_lines = [*lines[:start_idx], *lines[end_idx + 1 :]]
        focus_start = max(0, start_idx - 1)
        focus_end = min(len(updated_lines) - 1, start_idx + 1)
        verb = f"Deleted lines {start_idx + 1}-{end_idx + 1}"

    relocated = start_relocated or end_relocated
    if relocated:
        verb += " (relocated via hash anchor)"

    updated_text = _join_preserving_eol(
        updated_lines,
        eol=eol,
        trailing_newline=trailing_newline,
    )
    context = format_annotated_slice(
        updated_lines,
        start_idx=focus_start - 2,
        end_idx=focus_end + 2,
    )
    return HashEditOutcome(
        updated_text=updated_text,
        start_line=start_idx + 1,
        end_line=end_idx + 1,
        relocated=relocated,
        summary=verb,
        annotated_context=context,
    )


def _thread_key() -> str:
    try:
        cfg: Any = get_config()
    except RuntimeError:
        return _DEFAULT_THREAD_KEY
    if not isinstance(cfg, dict):
        return _DEFAULT_THREAD_KEY
    configurable = cfg.get("configurable")
    if not isinstance(configurable, dict):
        return _DEFAULT_THREAD_KEY
    tid = configurable.get("thread_id")
    return tid if isinstance(tid, str) and tid else _DEFAULT_THREAD_KEY


def _with_hashline_edit_schema(tool: Any) -> Any:
    if not isinstance(tool, BaseTool):
        return tool
    if _tool_base_name(str(tool.name or "")) != "edit_file":
        return tool
    schema = tool.args_schema
    if isinstance(schema, type) and issubclass(schema, _HashlineEditFileSchema):
        return tool
    has_base_dir = isinstance(schema, type) and issubclass(schema, BaseModel) and "base_dir" in schema.model_fields
    if (
        isinstance(schema, type)
        and issubclass(schema, BaseModel)
        and not (issubclass(schema, EditFileSchema) or "old_string" in schema.model_fields)
    ):
        return tool
    target_schema = _HashlineEditFileWithBaseDirSchema if has_base_dir else _HashlineEditFileSchema
    desc = str(tool.description or "")
    if "start_anchor" not in desc:
        desc = desc.rstrip() + _HASHLINE_DESCRIPTION_SUFFIX
    return tool.model_copy(update={"args_schema": target_schema, "description": desc})


def _annotate_model_request(request: ModelRequest) -> ModelRequest:
    tools = list(request.tools or [])
    rewritten = [_with_hashline_edit_schema(tool) for tool in tools]
    if all(updated is original for updated, original in zip(rewritten, tools, strict=True)):
        return request
    return request.override(tools=rewritten)


def _strip_hashline_args(request: ToolCallRequest) -> ToolCallRequest:
    raw_args: Any = request.tool_call.get("args")
    if not isinstance(raw_args, dict):
        return request
    if not (_HASHLINE_ARG_KEYS & raw_args.keys()):
        return request
    cleaned = {k: v for k, v in raw_args.items() if k not in _HASHLINE_ARG_KEYS}
    new_call: ToolCall = {
        "name": request.tool_call["name"],
        "args": cleaned,
        "id": request.tool_call.get("id"),
    }
    if request.tool_call.get("type") == "tool_call":
        new_call["type"] = "tool_call"
    override = getattr(request, "override", None)
    if callable(override):
        updated = override(tool_call=new_call)
        if isinstance(updated, ToolCallRequest):
            return updated
    request.tool_call = new_call
    return request


def _decode_download(file_path: str, responses: list[FileDownloadResponse]) -> tuple[str | None, str | None]:
    if not responses:
        return None, f"Error: failed to read {file_path!r}: empty backend response."
    resp = responses[0]
    if resp.error:
        return None, f"Error: cannot read {file_path!r}: {resp.error}."
    if resp.content is None:
        return None, f"Error: cannot read {file_path!r}: no file content returned."
    try:
        return resp.content.decode("utf-8"), None
    except UnicodeDecodeError as exc:
        return None, f"Error: cannot apply hash-anchored edit to non-UTF-8 file {file_path!r}: {exc}"


def _annotate_content_block(block: Any) -> tuple[Any, dict[int, NeighborGuard]]:
    if isinstance(block, str):
        annotated, guards = annotate_read_file_output(block)
        return (annotated, guards) if guards else (block, {})
    if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
        annotated, guards = annotate_read_file_output(block["text"])
        return ({**block, "text": annotated}, guards) if guards else (block, {})
    return block, {}


def _annotate_tool_message(
    msg: ToolMessage,
) -> tuple[ToolMessage, dict[int, NeighborGuard]]:
    if getattr(msg, "status", None) == "error":
        return msg, {}
    content: Any = msg.content
    if isinstance(content, str):
        annotated, guards = annotate_read_file_output(content)
        return (msg.model_copy(update={"content": annotated}), guards) if guards else (msg, {})
    if not isinstance(content, list):
        return msg, {}
    merged_guards: dict[int, NeighborGuard] = {}
    new_blocks: list[Any] = []
    for block in content:
        updated_block, guards = _annotate_content_block(block)
        if guards:
            merged_guards.update(guards)
        new_blocks.append(updated_block)
    if not merged_guards:
        return msg, {}
    return msg.model_copy(update={"content": new_blocks}), merged_guards


class HashlineEditMiddleware(AgentMiddleware[Any, Any]):
    """Annotate ``read_file`` with line hashes and enable hash-anchored ``edit_file``."""

    def __init__(self, *, backend: BackendProtocol) -> None:
        super().__init__()
        self._backend = backend
        self._lock = RLock()
        self._snapshots: OrderedDict[str, OrderedDict[str, dict[int, NeighborGuard]]] = OrderedDict()

    def _record_snapshot(self, file_path: str, guards: dict[int, NeighborGuard], *, replace: bool = False) -> None:
        if not file_path or not guards:
            return
        tid = _thread_key()
        key = _normalize_path(file_path)
        with self._lock:
            thread_ledger = self._snapshots.get(tid)
            if thread_ledger is None:
                thread_ledger = OrderedDict()
                self._snapshots[tid] = thread_ledger
                while len(self._snapshots) > _MAX_TRACKED_THREADS:
                    self._snapshots.popitem(last=False)
            else:
                self._snapshots.move_to_end(tid)

            existing = thread_ledger.get(key)
            if replace or existing is None:
                thread_ledger[key] = dict(guards)
            else:
                existing.update(guards)
            thread_ledger.move_to_end(key)
            while len(thread_ledger) > _MAX_TRACKED_PATHS:
                thread_ledger.popitem(last=False)

    def _get_snapshot(self, file_path: str) -> dict[int, NeighborGuard] | None:
        tid = _thread_key()
        key = _normalize_path(file_path)
        with self._lock:
            thread_ledger = self._snapshots.get(tid)
            if thread_ledger is None:
                return None
            existing = thread_ledger.get(key)
            return dict(existing) if existing is not None else None

    def _error_message(self, request: ToolCallRequest, text: str) -> ToolMessage:
        tool_name = str(request.tool_call.get("name") or "edit_file")
        call_id = str(request.tool_call.get("id") or "")
        return ToolMessage(content=text, name=tool_name, tool_call_id=call_id, status="error")

    def _handle_read_result(
        self,
        request: ToolCallRequest,
        result: ToolMessage | Command[Any],
    ) -> ToolMessage | Command[Any]:
        raw_args = request.tool_call.get("args") or {}
        file_path = _path_from_tool_args("read_file", raw_args) if isinstance(raw_args, dict) else None

        if isinstance(result, ToolMessage):
            updated, guards = _annotate_tool_message(result)
            if file_path and guards:
                self._record_snapshot(file_path, guards)
            return updated

        if isinstance(result, Command) and isinstance(result.update, dict):
            messages = result.update.get("messages")
            if isinstance(messages, list):
                changed = False
                out_msgs: list[Any] = []
                for item in messages:
                    if isinstance(item, ToolMessage):
                        updated_msg, guards = _annotate_tool_message(item)
                        if guards:
                            changed = True
                            if file_path:
                                self._record_snapshot(file_path, guards)
                        out_msgs.append(updated_msg)
                    else:
                        out_msgs.append(item)
                if changed:
                    return Command(
                        graph=result.graph,
                        update={**result.update, "messages": out_msgs},
                        resume=result.resume,
                        goto=result.goto,
                    )
        return result

    def _parse_hash_edit_args(
        self,
        request: ToolCallRequest,
    ) -> tuple[str, str, str | None, str, HashEditMode] | ToolMessage | None:
        """Return parsed Hashline args, an error ToolMessage, or ``None`` for standard mode."""
        raw_args: Any = request.tool_call.get("args")
        if not isinstance(raw_args, dict):
            return None
        start_raw = raw_args.get("start_anchor")
        end_raw = raw_args.get("end_anchor")
        has_start = isinstance(start_raw, str) and bool(start_raw.strip())
        has_end = isinstance(end_raw, str) and bool(end_raw.strip())

        if not has_start and not has_end:
            return None
        if not has_start:
            return self._error_message(
                request,
                "Error: `end_anchor` requires `start_anchor` (e.g. `start_anchor='12#a7c'`).",
            )
        file_path = raw_args.get("file_path")
        if not isinstance(file_path, str) or not file_path.strip():
            return self._error_message(request, "Error: `file_path` is required for hash-anchored editing.")
        edit_mode_raw = raw_args.get("edit_mode") or "replace"
        if not isinstance(edit_mode_raw, str) or edit_mode_raw not in _VALID_EDIT_MODES:
            return self._error_message(
                request,
                f"Error: invalid `edit_mode` {edit_mode_raw!r}; expected one of {sorted(_VALID_EDIT_MODES)}.",
            )
        new_string_raw = raw_args.get("new_string", "")
        new_string = "" if new_string_raw is None else str(new_string_raw)
        end_anchor = end_raw.strip() if isinstance(end_raw, str) and end_raw.strip() else None
        return (
            file_path,
            str(start_raw).strip(),
            end_anchor,
            new_string,
            edit_mode_raw,  # type: ignore[return-value]
        )

    def _finish_hash_edit(
        self,
        request: ToolCallRequest,
        file_path: str,
        outcome: HashEditOutcome,
        upload_error: str | None,
    ) -> ToolMessage:
        if upload_error is not None:
            return self._error_message(request, f"Error: failed to write {file_path!r}: {upload_error}.")
        new_lines, _, _ = _split_preserving_eol(outcome.updated_text)
        self._record_snapshot(file_path, _snapshot_from_lines(new_lines), replace=True)
        tool_name = str(request.tool_call.get("name") or "edit_file")
        call_id = str(request.tool_call.get("id") or "")
        body = f"Successfully edited {file_path}: {outcome.summary}.\nUpdated lines:\n{outcome.annotated_context}"
        return ToolMessage(content=body, name=tool_name, tool_call_id=call_id)

    def _run_hash_edit_sync(
        self,
        request: ToolCallRequest,
        parsed: tuple[str, str, str | None, str, HashEditMode],
    ) -> ToolMessage:
        file_path, start_anchor, end_anchor, new_string, edit_mode = parsed
        text, err = _decode_download(file_path, self._backend.download_files([file_path]))
        if err is not None or text is None:
            return self._error_message(request, err or f"Error: failed to read {file_path!r}.")
        try:
            outcome = apply_hashline_edit(
                text,
                start_anchor=start_anchor,
                end_anchor=end_anchor,
                new_string=new_string,
                edit_mode=edit_mode,
                snapshot=self._get_snapshot(file_path),
            )
        except _AnchorError as exc:
            return self._error_message(request, f"Error: {exc}")
        upload_responses = self._backend.upload_files([(file_path, outcome.updated_text.encode("utf-8"))])
        upload_error = upload_responses[0].error if upload_responses else "empty backend response"
        return self._finish_hash_edit(request, file_path, outcome, upload_error)

    async def _run_hash_edit_async(
        self,
        request: ToolCallRequest,
        parsed: tuple[str, str, str | None, str, HashEditMode],
    ) -> ToolMessage:
        file_path, start_anchor, end_anchor, new_string, edit_mode = parsed
        text, err = _decode_download(file_path, await self._backend.adownload_files([file_path]))
        if err is not None or text is None:
            return self._error_message(request, err or f"Error: failed to read {file_path!r}.")
        try:
            outcome = apply_hashline_edit(
                text,
                start_anchor=start_anchor,
                end_anchor=end_anchor,
                new_string=new_string,
                edit_mode=edit_mode,
                snapshot=self._get_snapshot(file_path),
            )
        except _AnchorError as exc:
            return self._error_message(request, f"Error: {exc}")
        upload_responses = await self._backend.aupload_files([(file_path, outcome.updated_text.encode("utf-8"))])
        upload_error = upload_responses[0].error if upload_responses else "empty backend response"
        return self._finish_hash_edit(request, file_path, outcome, upload_error)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(_annotate_model_request(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(_annotate_model_request(request))

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        base = _tool_base_name(str(request.tool_call.get("name") or ""))
        if base == "read_file":
            return self._handle_read_result(request, handler(request))
        if base == "edit_file":
            parsed = self._parse_hash_edit_args(request)
            if isinstance(parsed, ToolMessage):
                return parsed
            if parsed is not None:
                return self._run_hash_edit_sync(request, parsed)
            return handler(_strip_hashline_args(request))
        return handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        base = _tool_base_name(str(request.tool_call.get("name") or ""))
        if base == "read_file":
            return self._handle_read_result(request, await handler(request))
        if base == "edit_file":
            parsed = self._parse_hash_edit_args(request)
            if isinstance(parsed, ToolMessage):
                return parsed
            if parsed is not None:
                return await self._run_hash_edit_async(request, parsed)
            return await handler(_strip_hashline_args(request))
        return await handler(request)


__all__ = [
    "HashEditMode",
    "HashEditOutcome",
    "HashlineEditMiddleware",
    "annotate_read_file_output",
    "apply_hashline_edit",
    "format_annotated_slice",
    "line_hash",
    "parse_anchor",
]
