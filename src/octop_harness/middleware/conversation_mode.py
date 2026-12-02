"""Turn-scoped Ask / Plan / Craft: allowlist tools, disable skills, restrict plan writes.

Hosts stamp ``configurable["conversation_mode"]`` (``ask`` | ``plan`` | ``craft``).
Unknown / missing → craft (full tools). Ask/Plan: unknown tools are denied.
Hosts may add extra read-only names via ``conversation_mode_extra_read_tools``.

The read-only MCP opt-in additionally requires the tool to belong to the
request's approved MCP set — a bare read-only flag is not enough. Trust order:

1. ``conversation_mode_readonly_mcp_tools`` (exact names; authoritative, also
   covers ``mcp_use_default``).
2. ``mcp_servers`` server names with the ``{server}_{tool}`` loader convention.
3. Compatibility fallback when neither is declared: MCP annotation metadata
   (``readOnlyHint``) on the tool. This cannot prove the tool was loaded by an
   MCP server, so hosts that need strict provenance should send (1).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable, Iterable
from typing import Any, Literal, cast

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.agents.middleware.types import AgentState
from langchain_core.messages import ToolMessage
from langchain_core.tools.base import BaseTool
from langgraph.config import get_config
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from octop_harness.mcp import is_readonly_tool
from octop_harness.middleware.runtime import runtime_config
from octop_harness.middleware.turn_note import insert_turn_note

logger = logging.getLogger(__name__)

ConversationMode = Literal["ask", "plan", "craft"]

CONFIG_MODE_KEY = "conversation_mode"
CONFIG_EXTRA_READ_KEY = "conversation_mode_extra_read_tools"
CONFIG_ALLOW_READONLY_MCP_KEY = "allow_readonly_mcp_in_restricted_modes"
CONFIG_READONLY_MCP_TOOLS_KEY = "conversation_mode_readonly_mcp_tools"

DEFAULT_CONVERSATION_MODE: ConversationMode = "craft"
_VALID_MODES: frozenset[str] = frozenset({"ask", "plan", "craft"})

ASK_READ_TOOLS: frozenset[str] = frozenset(
    {
        "ls",
        "read_file",
        "batch_probe_files",
        "glob",
        "grep",
        "web_fetch",
        "tavily_search",
        "brave_search",
        "google_search",
        "kimi_search",
        "deepseek_search",
        "yuanbao_search",
        "searchfree_search",
        "you_search",
        "current_time",
        "task_checkpoint",
        "tool_search",
    }
)
PLAN_WRITE_TOOLS: frozenset[str] = frozenset({"write_file", "edit_file"})
_FS_PATH_KEYS = ("file_path", "path")
_PLAN_SLUG_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,120}$")
_SKILL_DIR_MARKERS = ("/skills/", "/_builtin_skills/")

_ASK_HINT = (
    "You are in Ask mode: answer with read-only tools (file read, search, web fetch). "
    "Do not create, edit, delete, execute, or use skills. If the user needs changes, "
    "say they can switch to Plan or Craft mode."
)
_PLAN_HINT = (
    "You are in Plan mode: explore with read-only tools, then write a step-by-step plan "
    "to plans/<english-slug>.md (ASCII slug, e.g. plans/add-ask-plan-modes.md). "
    "You may create or edit only that plans/*.md file. Do not execute, edit other files, "
    "or use skills. When the plan file is written, stop and wait for the user to confirm."
)
_CRAFT_HINT = ""

_HINTS: dict[ConversationMode, str] = {
    "ask": _ASK_HINT,
    "plan": _PLAN_HINT,
    "craft": _CRAFT_HINT,
}


def parse_conversation_mode(value: object | None) -> ConversationMode:
    """Return a valid mode. ``None`` / unknown → craft."""
    if isinstance(value, str) and value in _VALID_MODES:
        return cast(ConversationMode, value)
    return DEFAULT_CONVERSATION_MODE


def is_allowed_plan_path(path: str) -> bool:
    """True when *path* is a single ``plans/<ascii-slug>.md`` workspace file."""
    raw = (path or "").strip().replace("\\", "/")
    if not raw or ".." in raw:
        return False
    parts = [p for p in raw.lstrip("/").split("/") if p and p != "."]
    if len(parts) != 2 or parts[0] != "plans":
        return False
    name = parts[1]
    if not name.endswith(".md"):
        return False
    return bool(_PLAN_SLUG_RE.fullmatch(name[:-3]))


def extra_read_tools(configurable: dict[str, Any] | None) -> frozenset[str]:
    raw = (configurable or {}).get(CONFIG_EXTRA_READ_KEY)
    if not isinstance(raw, list):
        return frozenset()
    return frozenset(str(name).strip() for name in raw if str(name).strip())


def allow_readonly_mcp_tools(configurable: dict[str, Any] | None) -> bool:
    return bool((configurable or {}).get(CONFIG_ALLOW_READONLY_MCP_KEY) is True)


def allowed_tool_names(
    mode: ConversationMode,
    *,
    extra_read: Iterable[str] = (),
) -> frozenset[str]:
    """Model-visible tool names for *mode*. Craft is unrestricted (empty sentinel)."""
    if mode == "craft":
        return frozenset()
    allowed = set(ASK_READ_TOOLS)
    allowed.update(str(name).strip() for name in extra_read if str(name).strip())
    if mode == "plan":
        allowed.update(PLAN_WRITE_TOOLS)
    return frozenset(allowed)


def _tool_base_name(name: str) -> str:
    trimmed = name.strip()
    slash = trimmed.rfind("/")
    return trimmed[slash + 1 :] if slash >= 0 else trimmed


def _tool_name(tool: BaseTool | dict[str, Any]) -> str:
    if isinstance(tool, dict):
        fn = tool.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            return str(fn["name"])
        if tool.get("name"):
            return str(tool["name"])
        return ""
    return str(getattr(tool, "name", "") or "")


def _explicit_readonly_mcp_whitelist(configurable: dict[str, Any] | None) -> frozenset[str] | None:
    """Exact tool names from the host whitelist; ``None`` when not supplied.

    An empty list is a meaningful "no MCP tool is approved" declaration, not an
    absent key, so callers must distinguish it from ``None``.
    """
    raw = (configurable or {}).get(CONFIG_READONLY_MCP_TOOLS_KEY)
    if not isinstance(raw, (list, tuple, set, frozenset)):
        return None
    return frozenset(str(name).strip() for name in raw if str(name).strip())


def readonly_mcp_tools(configurable: dict[str, Any] | None) -> frozenset[str]:
    """Explicit MCP tool names the host approved for restricted-mode read use."""
    explicit = _explicit_readonly_mcp_whitelist(configurable)
    return frozenset() if explicit is None else explicit


def _mcp_selection_declared(configurable: dict[str, Any]) -> bool:
    """True when the request enumerates the MCP tools/servers allowed this turn."""
    if _explicit_readonly_mcp_whitelist(configurable) is not None:
        return True
    return isinstance(configurable.get("mcp_servers"), (list, tuple))


def _from_approved_mcp(tool_name: str, configurable: dict[str, Any]) -> bool:
    """True when *tool_name* belongs to the request's approved MCP selection."""
    base = _tool_base_name(tool_name)
    explicit = _explicit_readonly_mcp_whitelist(configurable)
    if explicit is not None:
        # A supplied whitelist is authoritative: prefixes do not widen it.
        return base in explicit or tool_name in explicit
    servers = configurable.get("mcp_servers")
    if isinstance(servers, (list, tuple)):
        for server in servers:
            server_name = str(server).strip()
            # ``aload_mcp_tools`` loads MCP tools as ``{server}_{tool}``.
            if server_name and (base == server_name or base.startswith(f"{server_name}_")):
                return True
    return False


def _has_mcp_annotation_provenance(tool: Any) -> bool:
    """True when read-only came from MCP-style ``ToolAnnotations`` fields.

    Tools loaded through ``langchain-mcp-adapters`` carry the MCP annotations
    payload (``readOnlyHint``) in metadata/extras or as an object attribute.
    This is a compatibility fallback, not proof of the loading source: a host
    tool can be built with the same metadata, so strict hosts should send an
    explicit whitelist (``CONFIG_READONLY_MCP_TOOLS_KEY``) instead.
    """
    if tool is None:
        return False
    for holder in (getattr(tool, "metadata", None), getattr(tool, "extras", None)):
        if not isinstance(holder, dict):
            continue
        if holder.get("readOnlyHint") is True or holder.get("read_only_hint") is True:
            return True
        annotations = holder.get("annotations")
        if isinstance(annotations, dict) and (
            annotations.get("readOnlyHint") is True or annotations.get("read_only_hint") is True
        ):
            return True
    annotations_obj = getattr(tool, "annotations", None)
    if isinstance(annotations_obj, dict):
        return annotations_obj.get("readOnlyHint") is True or annotations_obj.get("read_only_hint") is True
    return getattr(annotations_obj, "readOnlyHint", False) is True


def _is_approved_readonly_mcp_tool(tool_name: str, tool: Any, configurable: dict[str, Any]) -> bool:
    """Ask/Plan approval for a read-only MCP tool.

    The opt-in flag alone never approves a tool: it must be read-only and belong
    to the request's approved MCP set. An explicit whitelist is authoritative;
    otherwise a ``mcp_servers`` prefix decides. Only when neither is declared
    does the compatibility fallback accept MCP annotation metadata — that
    fallback cannot prove MCP provenance and is documented as best-effort.
    """
    if not allow_readonly_mcp_tools(configurable):
        return False
    if not is_readonly_tool(tool):
        return False
    if _from_approved_mcp(tool_name, configurable):
        return True
    if _mcp_selection_declared(configurable):
        return False
    return _has_mcp_annotation_provenance(tool)


def _path_from_args(params: dict[str, Any]) -> str:
    for key in _FS_PATH_KEYS:
        raw = params.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return ""


def _mentions_skill_dir(text: str) -> bool:
    hay = text.replace("\\", "/")
    if not hay:
        return False
    padded = hay if hay.startswith("/") else f"/{hay}"
    return any(marker in padded for marker in _SKILL_DIR_MARKERS)


def _iter_arg_strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        out: list[str] = []
        for item in value.values():
            out.extend(_iter_arg_strings(item))
        return out
    if isinstance(value, (list, tuple)):
        nested: list[str] = []
        for item in value:
            nested.extend(_iter_arg_strings(item))
        return nested
    return []


def mode_from_configurable(configurable: dict[str, Any] | None) -> ConversationMode:
    return parse_conversation_mode((configurable or {}).get(CONFIG_MODE_KEY))


def _current_configurable() -> dict[str, Any]:
    try:
        cfg = get_config()
    except RuntimeError:
        return {}
    raw = cfg.get("configurable")
    return raw if isinstance(raw, dict) else {}


def _append_mode_note(request: ModelRequest[Any], hint: str) -> ModelRequest[Any]:
    """Put the mode hint after the user message so the system prompt stays stable."""
    cleaned = hint.strip()
    if not cleaned:
        return request
    return request.override(messages=insert_turn_note(list(request.messages or []), "[turn note]\n" + cleaned))


def _clear_skills_metadata(request: ModelRequest[Any]) -> ModelRequest[Any]:
    raw = request.state.get("skills_metadata")
    if not raw:
        return request
    new_state = cast(AgentState[Any], {**request.state, "skills_metadata": []})
    return request.override(state=new_state)


def apply_conversation_mode_to_request(request: ModelRequest[Any]) -> ModelRequest[Any]:
    """Filter Ask/Plan tools, drop skill catalog, and add the mode hint as a turn note."""
    configurable = runtime_config(request).get("configurable") or {}
    if not isinstance(configurable, dict):
        configurable = {}
    mode = mode_from_configurable(configurable)
    hint = _HINTS[mode]
    out = request
    if mode != "craft":
        allowed = allowed_tool_names(mode, extra_read=extra_read_tools(configurable))
        tools_in = list(request.tools or [])
        filtered = [
            t
            for t in tools_in
            if _tool_base_name(_tool_name(t)) in allowed
            or _is_approved_readonly_mcp_tool(_tool_name(t), t, configurable)
        ]
        if len(filtered) != len(tools_in):
            out = out.override(tools=filtered)
        out = _clear_skills_metadata(out)
    return _append_mode_note(out, hint)


def _blocked_message(*, tool_name: str, mode: ConversationMode, tool_call_id: str) -> ToolMessage:
    return ToolMessage(
        content=(
            f"Tool `{tool_name}` is not available in {mode} mode. "
            "Switch to Craft mode to run mutating or delegated tools."
        ),
        tool_call_id=tool_call_id,
        status="error",
    )


def _plan_path_blocked_message(*, path: str, tool_call_id: str) -> ToolMessage:
    return ToolMessage(
        content=(
            f"Plan mode may only write `plans/<ascii-slug>.md` (got {path!r}). Do not edit other workspace files."
        ),
        tool_call_id=tool_call_id,
        status="error",
    )


def _tool_block_reason(
    *,
    tool_name: str,
    args: dict[str, Any],
    mode: ConversationMode,
    extra_read: Iterable[str],
    readonly_tool: bool = False,
) -> ToolMessage | None:
    if mode == "craft":
        return None
    allowed = allowed_tool_names(mode, extra_read=extra_read)
    base = _tool_base_name(tool_name)
    if base not in allowed and not readonly_tool:
        return _blocked_message(tool_name=tool_name or base, mode=mode, tool_call_id="")
    if any(_mentions_skill_dir(chunk) for chunk in _iter_arg_strings(args)):
        return _blocked_message(tool_name=tool_name or base, mode=mode, tool_call_id="")
    if mode == "plan" and base in PLAN_WRITE_TOOLS:
        path = _path_from_args(args)
        if not is_allowed_plan_path(path):
            return _plan_path_blocked_message(path=path, tool_call_id="")
    return None


class ConversationModeMiddleware(AgentMiddleware[Any, Any]):
    """Apply turn ``conversation_mode`` from LangGraph configurable."""

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        return handler(apply_conversation_mode_to_request(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        return await handler(apply_conversation_mode_to_request(request))

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        blocked = self._maybe_block(request)
        if blocked is not None:
            return blocked
        return handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        blocked = self._maybe_block(request)
        if blocked is not None:
            return blocked
        return await handler(request)

    def _maybe_block(self, request: ToolCallRequest) -> ToolMessage | None:
        configurable = _current_configurable()
        mode = mode_from_configurable(configurable)
        tool_name = str(request.tool_call.get("name") or "")
        raw_args = request.tool_call.get("args") or {}
        args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
        blocked = _tool_block_reason(
            tool_name=tool_name,
            args=args,
            mode=mode,
            extra_read=extra_read_tools(configurable),
            readonly_tool=_is_approved_readonly_mcp_tool(tool_name, request.tool, configurable),
        )
        if blocked is None:
            return None
        logger.info("ConversationMode blocked tool %s (mode=%s)", tool_name, mode)
        return ToolMessage(
            content=blocked.content,
            tool_call_id=str(request.tool_call.get("id") or ""),
            status="error",
        )


__all__ = [
    "ASK_READ_TOOLS",
    "CONFIG_EXTRA_READ_KEY",
    "CONFIG_MODE_KEY",
    "CONFIG_READONLY_MCP_TOOLS_KEY",
    "DEFAULT_CONVERSATION_MODE",
    "PLAN_WRITE_TOOLS",
    "ConversationMode",
    "ConversationModeMiddleware",
    "allowed_tool_names",
    "apply_conversation_mode_to_request",
    "extra_read_tools",
    "is_allowed_plan_path",
    "mode_from_configurable",
    "parse_conversation_mode",
    "readonly_mcp_tools",
]
