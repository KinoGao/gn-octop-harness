"""Unified client-side and provider-native progressive tool loading."""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
from threading import RLock
from typing import Annotated, Any, Literal, NotRequired, cast

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ProviderToolSearchMiddleware,
)
from langchain.agents.middleware.types import AgentState, OmitFromInput
from langchain.tools import ToolRuntime
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.config import get_config
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command
from pydantic import BaseModel, Field

from octop_harness.middleware.turn_note import is_synthetic_human_message

_TOOL_SEARCH_NAME = "tool_search"
_MAX_THREAD_CATALOGS = 2048
_COMPACT_MCP_THRESHOLD = 15
_MAX_PRELOADED_TOOLS = 3
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_DEFERRED_DESCRIPTION_SUFFIX = "\n\n[Deferred reference: call tool_search before use.]"
_SUPPORTED_NATIVE_PROVIDERS = frozenset({"openai", "anthropic"})


def _merge_loaded_tool_names(left: list[str] | None, right: list[str] | None) -> list[str]:
    """Union concurrent tool-search updates in deterministic order."""
    return sorted(set(left or ()) | set(right or ()))


class ClientToolSearchState(AgentState[Any]):
    """Persistent per-thread state used by client-side tool search."""

    loaded_tool_names: NotRequired[
        Annotated[
            list[str],
            OmitFromInput,
            _merge_loaded_tool_names,
        ]
    ]


class ToolSearchInput(BaseModel):
    """Arguments accepted by the provider-agnostic search tool."""

    query: str = Field(description="Short capability keywords in Chinese or English.")
    max_results: int = Field(default=3, ge=1, le=5)


class _DeferredToolInput(BaseModel):
    """Empty schema used by model-facing deferred tool references."""


class _ToolDescriptor(BaseModel):
    name: str
    description: str
    preloaded: bool = False


def _mentioned_tools(request: ModelRequest, names: set[str]) -> set[str]:
    """Offer explicitly named schemas first, then relevant help and capability lookups."""
    if not names:
        return set()
    latest = next(
        (m for m in reversed(request.messages) if isinstance(m, HumanMessage) and not is_synthetic_human_message(m)),
        None,
    )
    if latest is None:
        return set()
    text = latest.text
    mentions = re.findall(r"[A-Za-z0-9_-]{4,}", text)
    result: set[str] = set()
    for word in dict.fromkeys(mentions):
        if word in names:
            result.add(word)
        else:
            matches = [name for name in names if name.endswith(f"_{word}")]
            if len(matches) == 1:
                result.add(matches[0])
        if len(result) == _MAX_PRELOADED_TOOLS:
            return result

    suffixes: list[str] = []
    if re.search(r"能力清单|支持哪些|有什么功能|能做什么|哪些能力|\bcapabilities\b", text, re.IGNORECASE):
        suffixes.append("_capabilities")
    if re.search(r"使用帮助|怎么用|用法|查看帮助|\b(?:usage|help)\b", text, re.IGNORECASE):
        suffixes.append("_help")
    if suffixes:
        candidates = sorted(name for name in names - result if name.endswith(tuple(suffixes)))
        result.update(candidates[: _MAX_PRELOADED_TOOLS - len(result)])
    return result


def _thread_key(config: Mapping[str, Any] | None) -> str | None:
    if not config:
        return None
    configurable = config.get("configurable")
    if not isinstance(configurable, Mapping):
        return None
    thread_id = configurable.get("thread_id")
    if thread_id is None:
        return None
    return str(thread_id)


def _current_thread_key() -> str | None:
    try:
        return _thread_key(get_config())
    except RuntimeError:
        return None


def _loaded_names(state: Any) -> frozenset[str]:
    if not isinstance(state, Mapping):
        return frozenset()
    value = state.get("loaded_tool_names")
    if not isinstance(value, list | tuple | set | frozenset):
        return frozenset()
    return frozenset(str(name) for name in value)


def _is_self_deferred(tool: BaseTool) -> bool:
    extras = tool.extras if isinstance(tool.extras, dict) else {}
    return extras.get("defer_loading") is True


def _make_eager(tool: Any) -> Any:
    """Return a tool copy without a provider-specific defer marker."""
    if not isinstance(tool, BaseTool) or not _is_self_deferred(tool):
        return tool
    extras = dict(tool.extras or {})
    extras.pop("defer_loading", None)
    return tool.model_copy(update={"extras": extras})


def _cjk_segments(text: str) -> list[str]:
    return _CJK_RE.findall(text)


def _tokens(text: str) -> set[str]:
    ascii_tokens = set(_TOKEN_RE.findall(text.lower().replace("_", " ")))
    normalized = {token[:-1] if len(token) > 3 and token.endswith("s") else token for token in ascii_tokens}
    for segment in _cjk_segments(text):
        if len(segment) == 1:
            normalized.add(segment)
        else:
            normalized.add(segment)
            for idx in range(len(segment) - 1):
                normalized.add(segment[idx : idx + 2])
    return normalized


def _search_score(query: str, descriptor: _ToolDescriptor) -> int:
    query_tokens = _tokens(query)
    if not query_tokens:
        return 0
    name_tokens = _tokens(descriptor.name)
    description_tokens = _tokens(descriptor.description)
    normalized_query = "_".join(_TOKEN_RE.findall(query.lower()))
    score = 40 * len(query_tokens & name_tokens)
    score += 5 * len(query_tokens & description_tokens)
    if normalized_query and normalized_query in descriptor.name.lower():
        score += 100
    for segment in _cjk_segments(query):
        if segment in descriptor.name:
            score += 100
        elif segment in descriptor.description:
            score += 30
    return score


class ToolSearchMiddleware(AgentMiddleware[ClientToolSearchState, Any]):
    """Own progressive discovery, loading state, and execution gating.

    ``client`` mode exposes lightweight name/description references and uses an
    ordinary ``tool_search`` function, so any function-calling model can use it.
    ``native`` mode delegates the same authorized inventory to the provider's
    hosted OpenAI/Anthropic search protocol. In both modes the complete real tool
    set remains registered with the graph for normal guarded execution.
    """

    state_schema = ClientToolSearchState

    def __init__(
        self,
        *,
        deferred_tools: frozenset[str],
        mcp_tool_names: frozenset[str] | None = None,
        defer_mcp_tools: bool = False,
        defer_mcp_tools_threshold: int = 0,
        mode: Literal["client", "native"] = "client",
        fallback: Literal["eager", "error"] = "eager",
    ) -> None:
        super().__init__()
        self._deferred_tools = deferred_tools
        self._mcp_tool_names = mcp_tool_names or frozenset()
        self._defer_mcp_tools = defer_mcp_tools
        self._defer_mcp_tools_threshold = max(0, int(defer_mcp_tools_threshold))
        self._mode = mode
        self._fallback = fallback
        self._catalogs: OrderedDict[str, dict[str, _ToolDescriptor]] = OrderedDict()
        self._catalog_lock = RLock()
        client_tools = [
            StructuredTool.from_function(
                name=_TOOL_SEARCH_NAME,
                description=(
                    "Load the full input schemas for deferred tool references. Deferred tools "
                    "are already listed by name and description, but must be searched before "
                    "use. Search with short capability keywords (Chinese or English), then call "
                    "a returned tool by its real name."
                ),
                func=self._tool_search,
                coroutine=self._atool_search,
                args_schema=ToolSearchInput,
                infer_schema=False,
                metadata={"read_only": True},
            )
        ]
        self.tools = client_tools if mode == "client" else []

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        if self._mode == "client":
            return handler(self._prepare_client(request))
        prepared, delegate = self._prepare_native(request)
        if delegate is None:
            return handler(prepared)
        return cast(ModelResponse, delegate.wrap_model_call(prepared, handler))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        if self._mode == "client":
            return await handler(self._prepare_client(request))
        prepared, delegate = self._prepare_native(request)
        if delegate is None:
            return await handler(prepared)
        return cast(ModelResponse, await delegate.awrap_model_call(prepared, handler))

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        if self._mode == "native":
            return handler(request)
        blocked = self._unloaded_error(request)
        return blocked if blocked is not None else handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        if self._mode == "native":
            return await handler(request)
        blocked = self._unloaded_error(request)
        return blocked if blocked is not None else await handler(request)

    def _should_defer_mcp_for_tools(self, tools: list[Any]) -> bool:
        if self._defer_mcp_tools:
            return True
        if self._defer_mcp_tools_threshold <= 0 or not self._mcp_tool_names:
            return False
        visible_mcp = sum(1 for tool in tools if isinstance(tool, BaseTool) and tool.name in self._mcp_tool_names)
        return visible_mcp > self._defer_mcp_tools_threshold

    def _prepare_client(self, request: ModelRequest) -> ModelRequest:
        tools = list(request.tools or [])
        defer_mcp = self._should_defer_mcp_for_tools(tools)
        selected: dict[str, BaseTool] = {}
        eager: list[Any] = []
        provider_tools: list[Any] = []

        for tool in tools:
            if not isinstance(tool, BaseTool):
                provider_tools.append(tool)
                continue
            if tool.name == _TOOL_SEARCH_NAME:
                continue
            should_defer = tool.name in self._deferred_tools or _is_self_deferred(tool)
            if defer_mcp and tool.name in self._mcp_tool_names:
                should_defer = True
            if should_defer:
                selected[tool.name] = tool
            else:
                eager.append(tool)

        # A placeholder per remote tool still pays the provider's function
        # schema overhead and repeats the entire description on every step.
        # Keep the index request-local so concurrent selections stay isolated.
        compact = selected.keys() & self._mcp_tool_names
        if len(compact) <= _COMPACT_MCP_THRESHOLD:
            compact.clear()
        preloaded = _mentioned_tools(request, compact)
        self._remember_catalog(self._request_thread_key(), selected, preloaded)
        loaded = _loaded_names(request.state) | preloaded
        indexed = compact - loaded
        deferred_tools = [
            _make_eager(selected[name]) if name in loaded else self._deferred_reference(selected[name])
            for name in sorted(selected)
            if name not in indexed
        ]
        search_tools = self.tools if selected else []
        if indexed:
            entries = [
                f"{name} {' '.join((selected[name].description or '')[:60].split())}" for name in sorted(indexed)
            ]
            description = (
                "Load a tool by exact name or capability keywords (Chinese or English). "
                "Search before calling a listed tool. Available for this turn:\n" + "\n".join(entries)
            )
            search_tools = [self.tools[0].model_copy(update={"description": description})]
        return request.override(tools=[*eager, *search_tools, *deferred_tools, *provider_tools])

    def _request_thread_key(self) -> str | None:
        return _current_thread_key()

    def _prepare_native(
        self,
        request: ModelRequest,
    ) -> tuple[ModelRequest, ProviderToolSearchMiddleware | None]:
        tools = list(request.tools or [])
        defer_mcp = self._should_defer_mcp_for_tools(tools)
        visible_names = {tool.name for tool in tools if isinstance(tool, BaseTool)}
        selected = self._deferred_tools & visible_names
        if defer_mcp:
            selected |= self._mcp_tool_names & visible_names

        has_deferred = bool(selected) or any(isinstance(tool, BaseTool) and _is_self_deferred(tool) for tool in tools)
        if not has_deferred:
            return request, None

        enabled = getattr(request.model, "_harness_native_tool_search", False) is True
        provider = getattr(request.model, "_harness_tool_search_provider", None)
        if not (enabled and provider in _SUPPORTED_NATIVE_PROVIDERS):
            if self._fallback == "error":
                model_name = request.model.__class__.__name__
                raise ValueError(
                    "Native tool search is configured for this request, but "
                    f"model {model_name!r} does not advertise OpenAI or Anthropic "
                    "hosted tool-search support",
                )
            eager_tools = [_make_eager(tool) for tool in tools]
            if eager_tools == tools:
                return request, None
            return request.override(tools=eager_tools), None

        searchable: list[str | BaseTool] = []
        searchable.extend(sorted(selected))
        return request, ProviderToolSearchMiddleware(searchable_tools=searchable)

    @staticmethod
    def _deferred_reference(tool: BaseTool) -> BaseTool:
        extras = dict(tool.extras or {})
        extras.pop("defer_loading", None)
        return tool.model_copy(
            update={
                "args_schema": _DeferredToolInput,
                "description": f"{tool.description or ''}{_DEFERRED_DESCRIPTION_SUFFIX}",
                "extras": extras,
            }
        )

    def _remember_catalog(self, thread_key: str | None, tools: Mapping[str, BaseTool], preloaded: set[str]) -> None:
        if thread_key is None:
            return
        catalog = {
            name: _ToolDescriptor(name=name, description=(tool.description or "")[:320], preloaded=name in preloaded)
            for name, tool in tools.items()
        }
        with self._catalog_lock:
            self._catalogs[thread_key] = catalog
            self._catalogs.move_to_end(thread_key)
            while len(self._catalogs) > _MAX_THREAD_CATALOGS:
                self._catalogs.popitem(last=False)

    def _catalog(self, thread_key: str | None) -> dict[str, _ToolDescriptor]:
        if thread_key is None:
            return {}
        with self._catalog_lock:
            return dict(self._catalogs.get(thread_key, {}))

    def _tool_search(
        self,
        runtime: ToolRuntime[Any, ClientToolSearchState],
        query: str,
        max_results: int,
    ) -> Command[Any]:
        return self._search(query, max_results, runtime)

    async def _atool_search(
        self,
        runtime: ToolRuntime[Any, ClientToolSearchState],
        query: str,
        max_results: int,
    ) -> Command[Any]:
        return self._search(query, max_results, runtime)

    def _search(
        self,
        query: str,
        max_results: int,
        runtime: ToolRuntime[Any, ClientToolSearchState],
    ) -> Command[Any]:
        catalog = self._catalog(_thread_key(runtime.config))
        exact = catalog.get(query.strip())
        if exact is not None:
            matches = [exact]
        else:
            ranked = sorted(
                ((_search_score(query, descriptor), descriptor) for descriptor in catalog.values()),
                key=lambda item: (-item[0], item[1].name),
            )
            matches = [descriptor for score, descriptor in ranked if score > 0][:max_results]
        if matches:
            lines = ["Loaded tools:"]
            lines.extend(f"- {item.name}: {item.description}" for item in matches)
            lines.append("These tool schemas are available on the next model step.")
        else:
            lines = ["No deferred tools matched. Try broader Chinese or English capability keywords."]
        return Command(
            update={
                "loaded_tool_names": [item.name for item in matches],
                "messages": [
                    ToolMessage(
                        content="\n".join(lines),
                        tool_call_id=runtime.tool_call_id or "",
                    )
                ],
            }
        )

    def _unloaded_error(self, request: ToolCallRequest) -> ToolMessage | Command[Any] | None:
        name = str(request.tool_call.get("name", ""))
        if name == _TOOL_SEARCH_NAME:
            return None
        catalog = self._catalog(_thread_key(request.runtime.config))
        deferred = name in self._deferred_tools or name in catalog
        if self._defer_mcp_tools and name in self._mcp_tool_names:
            deferred = True
        if request.tool is not None and _is_self_deferred(request.tool):
            deferred = True
        if not deferred:
            return None
        if name in catalog and (catalog[name].preloaded or name in _loaded_names(request.state)):
            return None
        tool_call_id = str(request.tool_call.get("id", ""))
        if name in catalog:
            payload = {
                "schema_version": 1,
                "type": "tool_activation_error",
                "tool": name,
                "status": "failed",
                "is_error": True,
                "message": f"The schema for tool {name!r} was not loaded before invocation.",
                "error": {
                    "code": "tool_schema_not_loaded",
                    "category": "tool_loading",
                    "message": f"The schema for tool {name!r} was not loaded before invocation.",
                    "retryable": True,
                    "safe_to_resubmit": True,
                },
                "remediation": {
                    "action": "retry_with_loaded_schema",
                    "model_instruction": (
                        "The full tool schema is now activated. Retry once on the next model step "
                        "using the loaded schema; do not guess arguments."
                    ),
                },
            }
            return Command(
                update={
                    "loaded_tool_names": [name],
                    "messages": [
                        ToolMessage(
                            content=json.dumps(payload, separators=(",", ":")),
                            tool_call_id=tool_call_id,
                            status="error",
                        )
                    ],
                }
            )
        payload = {
            "schema_version": 1,
            "type": "tool_activation_error",
            "tool": name,
            "status": "failed",
            "is_error": True,
            "message": f"Tool {name!r} is not available in this request.",
            "error": {
                "code": "tool_not_authorized",
                "category": "authorization",
                "message": f"Tool {name!r} is not available in this request.",
                "retryable": False,
                "safe_to_resubmit": False,
            },
            "remediation": {
                "action": "contact_administrator",
                "model_instruction": (
                    "Do not retry or attempt to bypass tool availability. Explain that the tool "
                    "is unavailable in the current runtime."
                ),
            },
        }
        return ToolMessage(
            content=json.dumps(payload, separators=(",", ":")),
            tool_call_id=tool_call_id,
            status="error",
        )


__all__ = [
    "ClientToolSearchState",
    "ToolSearchInput",
    "ToolSearchMiddleware",
]
