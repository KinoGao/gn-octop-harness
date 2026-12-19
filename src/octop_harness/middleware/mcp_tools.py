"""``MCPToolMiddleware`` — per-request MCP server tool filtering."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import ToolMessage
from langchain_core.tools.base import BaseTool
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from octop_harness.mcp import (
    filter_tools_for_mcp_servers,
    prioritize_active_mcp_tools,
    resolve_active_mcp_servers,
)
from octop_harness.middleware.runtime import runtime_config
from octop_harness.middleware.turn_note import insert_turn_note

logger = logging.getLogger(__name__)


class MCPToolMiddleware(AgentMiddleware[Any, Any]):
    """Expose MCP tools only when the caller opts in on a per-request basis.

    By default (no ``mcp_servers`` / ``mcp_use_default`` on :class:`~octop_harness.request.ChatRequest`)
    all MCP tools are stripped from the model's tool list. Callers must set
    ``mcp_servers=[...]`` or ``mcp_use_default=True`` to enable them.
    """

    def __init__(
        self,
        *,
        server_names: frozenset[str],
        mcp_tool_names: frozenset[str],
        default_servers: list[str] | None,
    ) -> None:
        super().__init__()
        self._server_names = server_names
        self._mcp_tool_names = mcp_tool_names
        self._default_servers = list(default_servers) if default_servers else None

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(self._apply_filter(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(self._apply_filter(request))

    def _active_servers(self, configurable: dict[str, Any]) -> list[str] | None:
        try:
            active = resolve_active_mcp_servers(
                mcp_use_default=bool(configurable.get("mcp_use_default")),
                mcp_servers=configurable.get("mcp_servers"),
                default_servers=self._default_servers,
            )
        except ValueError:
            logger.warning("Invalid MCP server selection; hiding all MCP tools", exc_info=True)
            active = None

        if active is not None:
            unknown = sorted(set(active) - self._server_names)
            if unknown:
                logger.warning(
                    "ChatRequest references unknown MCP server(s) %s; configured: %s",
                    unknown,
                    sorted(self._server_names),
                )
                active = [s for s in active if s in self._server_names]
        return active

    def _inactive_tool(self, request: ToolCallRequest) -> ToolMessage | None:
        # A model can remember and emit an earlier turn's tool name even when
        # the current request no longer advertises it.
        name = request.tool_call["name"]
        if name not in self._mcp_tool_names:
            return None
        active = self._active_servers(request.runtime.config.get("configurable") or {})
        if filter_tools_for_mcp_servers(
            [request.tool_call],
            mcp_tool_names=self._mcp_tool_names,
            server_names=self._server_names,
            active_servers=active,
        ):
            return None
        return ToolMessage(
            f"Tool {name!r} is not selected for this turn. Use only tools offered for this turn.",
            tool_call_id=str(request.tool_call.get("id") or ""),
            status="error",
        )

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        blocked = self._inactive_tool(request)
        return blocked if blocked is not None else handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        blocked = self._inactive_tool(request)
        return blocked if blocked is not None else await handler(request)

    def _apply_filter(self, request: ModelRequest) -> ModelRequest:
        configurable = runtime_config(request).get("configurable") or {}
        active = self._active_servers(configurable)

        tools_in: list[BaseTool | dict[str, Any]] = list(request.tools or [])
        filtered = filter_tools_for_mcp_servers(
            tools_in,
            mcp_tool_names=self._mcp_tool_names,
            server_names=self._server_names,
            active_servers=active,
        )
        if active:
            filtered = prioritize_active_mcp_tools(
                filtered,
                mcp_tool_names=self._mcp_tool_names,
                active_servers=active,
            )
        mcp_in = sum(1 for t in tools_in if getattr(t, "name", "") in self._mcp_tool_names)
        mcp_out = sum(1 for t in filtered if getattr(t, "name", "") in self._mcp_tool_names)
        ima_out = [getattr(t, "name", "") for t in filtered if "ima" in getattr(t, "name", "")]
        logger.info(
            "MCPToolMiddleware filter: mcp_servers=%s active=%s tools=%d->%d mcp=%d->%d ima=%s",
            configurable.get("mcp_servers"),
            active,
            len(tools_in),
            len(filtered),
            mcp_in,
            mcp_out,
            ima_out[:4],
        )
        if active is None:
            return request.override(tools=filtered)
        note = (
            "[turn note]\nSelected MCP servers for this turn: "
            + (", ".join(active) if active else "none")
            + ". This selection replaces earlier turns."
        )
        if active:
            note += (
                " For requested connector operations, use the matching tools directly."
                " If a tool is indexed in tool_search, load it by exact name first."
            )
        return request.override(tools=filtered, messages=insert_turn_note(request.messages, note))


__all__ = ["MCPToolMiddleware"]
