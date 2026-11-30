"""Tests for turn-scoped Ask / Plan / Craft conversation mode."""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain.agents.middleware import ModelRequest
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.config import var_child_runnable_config
from langgraph.prebuilt.tool_node import ToolCallRequest

from octop_harness.middleware.conversation_mode import (
    CONFIG_READONLY_MCP_TOOLS_KEY,
    ConversationModeMiddleware,
    apply_conversation_mode_to_request,
    is_allowed_plan_path,
    parse_conversation_mode,
)
from octop_harness.request import ChatRequest


@contextmanager
def _configurable(**kwargs: object):
    token = var_child_runnable_config.set({"configurable": kwargs})
    try:
        yield
    finally:
        var_child_runnable_config.reset(token)


def _tool(name: str) -> StructuredTool:
    return StructuredTool.from_function(
        func=lambda: "x",
        name=name,
        description=name,
    )


def _tool_with_metadata(name: str, metadata: dict[str, object]) -> StructuredTool:
    return StructuredTool.from_function(
        func=lambda: "x",
        name=name,
        description=name,
        metadata=metadata,
    )


def test_parse_conversation_mode_defaults_unknown_to_craft() -> None:
    assert parse_conversation_mode("ask") == "ask"
    assert parse_conversation_mode("plan") == "plan"
    assert parse_conversation_mode("craft") == "craft"
    assert parse_conversation_mode(None) == "craft"
    assert parse_conversation_mode("agent") == "craft"


def test_is_allowed_plan_path() -> None:
    assert is_allowed_plan_path("plans/add-ask-plan-modes.md")
    assert is_allowed_plan_path("/plans/add-ask-plan-modes.md")
    assert not is_allowed_plan_path("plans/增加问答.md")
    assert not is_allowed_plan_path("src/foo.md")
    assert not is_allowed_plan_path("plans/../src/x.md")
    assert not is_allowed_plan_path("plans/sub/a.md")
    assert not is_allowed_plan_path("plans/foo.txt")


def test_ask_filters_write_and_keeps_read() -> None:
    request = ModelRequest(
        model=MagicMock(),
        messages=[],
        system_message=SystemMessage(content="base"),
        tools=[
            _tool("read_file"),
            _tool("write_file"),
            _tool("execute"),
            _tool("web_fetch"),
            _tool("cronjob_create"),
        ],
        state={"skills_metadata": [{"name": "demo"}]},
    )
    with _configurable(conversation_mode="ask"):
        out = apply_conversation_mode_to_request(request)
    names = [getattr(t, "name", None) for t in (out.tools or [])]
    assert names == ["read_file", "web_fetch"]
    assert out.state.get("skills_metadata") == []
    assert out.system_message is not None
    assert out.system_message.content == "base"
    assert "Ask mode" in str(out.messages[-1].content)


def test_ask_allows_host_read_tools() -> None:
    request = ModelRequest(
        model=MagicMock(),
        messages=[],
        tools=[_tool("search_knowledge"), _tool("write_file")],
    )
    with _configurable(
        conversation_mode="ask",
        conversation_mode_extra_read_tools=["search_knowledge"],
    ):
        out = apply_conversation_mode_to_request(request)
    names = [getattr(t, "name", None) for t in (out.tools or [])]
    assert names == ["search_knowledge"]


def test_plan_keeps_write_file_and_blocks_execute() -> None:
    request = ModelRequest(
        model=MagicMock(),
        messages=[],
        tools=[_tool("write_file"), _tool("edit_file"), _tool("execute"), _tool("read_file")],
    )
    with _configurable(conversation_mode="plan"):
        out = apply_conversation_mode_to_request(request)
    names = [getattr(t, "name", None) for t in (out.tools or [])]
    assert names == ["write_file", "edit_file", "read_file"]
    assert out.system_message is None
    assert "Plan mode" in str(out.messages[-1].content)


def test_craft_passthrough() -> None:
    tools = [_tool("write_file"), _tool("execute")]
    request = ModelRequest(
        model=MagicMock(),
        messages=[],
        system_message=SystemMessage(content="base"),
        tools=tools,
        state={"skills_metadata": [{"name": "demo"}]},
    )
    with _configurable(conversation_mode="craft"):
        out = apply_conversation_mode_to_request(request)
    assert [getattr(t, "name", None) for t in (out.tools or [])] == ["write_file", "execute"]
    assert out.state.get("skills_metadata") == [{"name": "demo"}]


@pytest.mark.asyncio
async def test_awrap_tool_call_blocks_ask_write() -> None:
    mw = ConversationModeMiddleware()
    request = ToolCallRequest(
        tool_call={"name": "write_file", "args": {"path": "a.md"}, "id": "c1"},
        tool=None,  # type: ignore[arg-type]
        state={},  # type: ignore[arg-type]
        runtime=None,  # type: ignore[arg-type]
    )
    handler = AsyncMock(return_value=ToolMessage(content="ran", tool_call_id="c1"))
    with _configurable(conversation_mode="ask"):
        result = await mw.awrap_tool_call(request, handler)
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "write_file" in result.content
    handler.assert_not_called()


@pytest.mark.asyncio
async def test_awrap_tool_call_plan_allows_plans_path() -> None:
    mw = ConversationModeMiddleware()
    request = ToolCallRequest(
        tool_call={
            "name": "write_file",
            "args": {"path": "plans/add-ask-plan-modes.md", "content": "# plan"},
            "id": "c1",
        },
        tool=None,  # type: ignore[arg-type]
        state={},  # type: ignore[arg-type]
        runtime=None,  # type: ignore[arg-type]
    )
    ok = ToolMessage(content="wrote", tool_call_id="c1")
    handler = AsyncMock(return_value=ok)
    with _configurable(conversation_mode="plan"):
        result = await mw.awrap_tool_call(request, handler)
    assert result is ok
    handler.assert_awaited_once()


@pytest.mark.asyncio
async def test_awrap_tool_call_plan_blocks_other_paths() -> None:
    mw = ConversationModeMiddleware()
    request = ToolCallRequest(
        tool_call={"name": "write_file", "args": {"path": "src/a.py"}, "id": "c1"},
        tool=None,  # type: ignore[arg-type]
        state={},  # type: ignore[arg-type]
        runtime=None,  # type: ignore[arg-type]
    )
    handler = AsyncMock()
    with _configurable(conversation_mode="plan"):
        result = await mw.awrap_tool_call(request, handler)
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "plans/" in result.content
    handler.assert_not_called()


@pytest.mark.asyncio
async def test_ask_blocks_skill_path_read() -> None:
    mw = ConversationModeMiddleware()
    request = ToolCallRequest(
        tool_call={"name": "read_file", "args": {"path": "skills/demo/SKILL.md"}, "id": "c1"},
        tool=None,  # type: ignore[arg-type]
        state={},  # type: ignore[arg-type]
        runtime=None,  # type: ignore[arg-type]
    )
    handler = AsyncMock()
    with _configurable(conversation_mode="ask"):
        result = await mw.awrap_tool_call(request, handler)
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    handler.assert_not_called()


def test_chat_request_stamps_conversation_mode() -> None:
    cfg = ChatRequest(messages="hi", conversation_mode="ask").to_runnable_config()
    assert cfg["configurable"]["conversation_mode"] == "ask"
    assert cfg["configurable"]["skills"] == []
    assert cfg["configurable"]["mcp_servers"] == []


def test_chat_request_plan_forces_no_mcp_skills() -> None:
    cfg = ChatRequest(
        messages="hi",
        conversation_mode="plan",
        skills=["demo"],
        mcp_servers=["github"],
        mcp_use_default=True,
    ).to_runnable_config()
    assert cfg["configurable"]["conversation_mode"] == "plan"
    assert cfg["configurable"]["skills"] == []
    assert cfg["configurable"]["mcp_servers"] == []
    assert "mcp_use_default" not in cfg["configurable"]


def test_chat_request_craft_leaves_skills() -> None:
    cfg = ChatRequest(messages="hi", conversation_mode="craft", skills=["demo"]).to_runnable_config()
    assert cfg["configurable"]["conversation_mode"] == "craft"
    assert cfg["configurable"]["skills"] == ["demo"]


def test_chat_request_stamps_readonly_mcp_whitelist() -> None:
    cfg = ChatRequest(
        messages="hi",
        conversation_mode="ask",
        mcp_servers=["ding"],
        allow_readonly_mcp_in_restricted_modes=True,
        readonly_mcp_tools=["ding_search", "  ", "ding_get"],
    ).to_runnable_config()

    assert cfg["configurable"][CONFIG_READONLY_MCP_TOOLS_KEY] == ["ding_search", "ding_get"]
    assert cfg["configurable"]["mcp_servers"] == ["ding"]


def test_chat_request_drops_readonly_mcp_whitelist_without_opt_in() -> None:
    cfg = ChatRequest(
        messages="hi",
        conversation_mode="plan",
        readonly_mcp_tools=["ding_search"],
    ).to_runnable_config()

    assert CONFIG_READONLY_MCP_TOOLS_KEY not in cfg["configurable"]


def test_apply_uses_runtime_config_when_get_config_empty() -> None:
    request = ModelRequest(
        model=MagicMock(),
        messages=[],
        tools=[_tool("write_file"), _tool("read_file")],
    )
    runtime = {"configurable": {"conversation_mode": "ask"}}
    with patch(
        "octop_harness.middleware.conversation_mode.runtime_config",
        return_value=runtime,
    ):
        out = apply_conversation_mode_to_request(request)
    names = [getattr(t, "name", None) for t in (out.tools or [])]
    assert names == ["read_file"]


def _filtered_names(tools: list[StructuredTool], **configurable: object) -> list[str]:
    request = ModelRequest(model=MagicMock(), messages=[], tools=list(tools))
    with _configurable(**configurable):
        out = apply_conversation_mode_to_request(request)
    return [getattr(t, "name", None) for t in (out.tools or [])]


async def _run_tool(
    mw: ConversationModeMiddleware,
    tool: StructuredTool,
    name: str,
    **configurable: object,
) -> ToolMessage:
    request = ToolCallRequest(
        tool_call={"name": name, "args": {}, "id": "c1", "type": "tool_call"},
        tool=tool,
        state={},  # type: ignore[arg-type]
        runtime=None,  # type: ignore[arg-type]
    )
    handler = AsyncMock(return_value=ToolMessage(content="ran", tool_call_id="c1"))
    with _configurable(**configurable):
        result = await mw.awrap_tool_call(request, handler)
    assert isinstance(result, ToolMessage)
    return result


def test_ask_filters_tools_by_readonly_mcp_approval() -> None:
    tools = [
        _tool_with_metadata("host_audit", {"read_only": True}),
        _tool_with_metadata("ding_search", {"readOnlyHint": True}),
        _tool_with_metadata("other_search", {"readOnlyHint": True}),
        _tool_with_metadata("ding_write", {}),
    ]

    names = _filtered_names(
        tools,
        conversation_mode="ask",
        allow_readonly_mcp_in_restricted_modes=True,
        mcp_servers=["ding"],
    )
    assert names == ["ding_search"]

    # Without the explicit opt-in even approved read-only MCP tools are hidden.
    names = _filtered_names(tools, conversation_mode="ask", mcp_servers=["ding"])
    assert names == []


def test_ask_readonly_mcp_provenance_fallback_without_server_list() -> None:
    annotated = _tool_with_metadata("ding_search", {"annotations": {"readOnlyHint": True}})
    bare_flag = _tool_with_metadata("host_audit", {"read_only": True})

    names = _filtered_names(
        [annotated, bare_flag],
        conversation_mode="ask",
        allow_readonly_mcp_in_restricted_modes=True,
    )
    assert names == ["ding_search"]


def test_ask_explicit_readonly_mcp_tool_names_cover_default_servers() -> None:
    names = _filtered_names(
        [
            _tool_with_metadata("ding_search", {"read_only": True}),
            _tool_with_metadata("other_search", {"read_only": True}),
        ],
        conversation_mode="ask",
        allow_readonly_mcp_in_restricted_modes=True,
        mcp_use_default=True,
        **{CONFIG_READONLY_MCP_TOOLS_KEY: ["ding_search"]},
    )
    assert names == ["ding_search"]


def test_explicit_readonly_mcp_whitelist_overrides_server_prefix() -> None:
    # A whitelisted name is allowed even without the server prefix...
    names = _filtered_names(
        [_tool_with_metadata("custom_ro", {"read_only": True})],
        conversation_mode="ask",
        allow_readonly_mcp_in_restricted_modes=True,
        mcp_servers=["ding"],
        **{CONFIG_READONLY_MCP_TOOLS_KEY: ["custom_ro"]},
    )
    assert names == ["custom_ro"]

    # ...and a prefix-matching tool outside the whitelist is not.
    names = _filtered_names(
        [_tool_with_metadata("ding_search", {"readOnlyHint": True})],
        conversation_mode="ask",
        allow_readonly_mcp_in_restricted_modes=True,
        mcp_servers=["ding"],
        **{CONFIG_READONLY_MCP_TOOLS_KEY: ["custom_ro"]},
    )
    assert names == []


def test_empty_readonly_mcp_whitelist_denies_prefix_tools() -> None:
    names = _filtered_names(
        [_tool_with_metadata("ding_search", {"readOnlyHint": True})],
        conversation_mode="ask",
        allow_readonly_mcp_in_restricted_modes=True,
        mcp_servers=["ding"],
        **{CONFIG_READONLY_MCP_TOOLS_KEY: []},
    )
    assert names == []


@pytest.mark.asyncio
async def test_explicit_readonly_mcp_whitelist_gates_tool_calls() -> None:
    mw = ConversationModeMiddleware()
    configurable: dict[str, object] = {
        "conversation_mode": "ask",
        "allow_readonly_mcp_in_restricted_modes": True,
        "mcp_servers": ["ding"],
        CONFIG_READONLY_MCP_TOOLS_KEY: ["custom_ro"],
    }

    blocked = await _run_tool(
        mw,
        _tool_with_metadata("ding_search", {"readOnlyHint": True}),
        "ding_search",
        **configurable,
    )
    assert blocked.status == "error"

    allowed = await _run_tool(
        mw,
        _tool_with_metadata("custom_ro", {"read_only": True}),
        "custom_ro",
        **configurable,
    )
    assert allowed.status != "error"


@pytest.mark.parametrize(
    ("tool_name", "metadata", "mcp_servers", "allowed"),
    [
        # Non-MCP read-only tool: the bare flag must not pass the gate.
        ("host_audit", {"read_only": True}, ["ding"], False),
        ("host_audit", {"read_only": True}, None, False),
        # Read-only tool from the request's approved MCP server.
        ("ding_search", {"readOnlyHint": True}, ["ding"], True),
        # Read-only MCP tool from an unapproved server.
        ("other_search", {"readOnlyHint": True}, ["ding"], False),
        # MCP tool with side effects stays blocked.
        ("ding_write", {}, ["ding"], False),
    ],
)
@pytest.mark.asyncio
async def test_ask_readonly_mcp_gate_on_tool_calls(
    tool_name: str,
    metadata: dict[str, object],
    mcp_servers: list[str] | None,
    allowed: bool,
) -> None:
    configurable: dict[str, object] = {
        "conversation_mode": "ask",
        "allow_readonly_mcp_in_restricted_modes": True,
    }
    if mcp_servers is not None:
        configurable["mcp_servers"] = mcp_servers
    result = await _run_tool(
        ConversationModeMiddleware(),
        _tool_with_metadata(tool_name, metadata),
        tool_name,
        **configurable,
    )

    assert (result.status != "error") is allowed


@pytest.mark.asyncio
async def test_craft_mode_ignores_readonly_mcp_gate() -> None:
    tool = _tool_with_metadata("host_audit", {"read_only": True})

    result = await _run_tool(
        ConversationModeMiddleware(),
        tool,
        "host_audit",
        conversation_mode="craft",
        allow_readonly_mcp_in_restricted_modes=True,
        mcp_servers=["ding"],
    )

    assert result.status != "error"
