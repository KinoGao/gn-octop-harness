"""Fork subagents must compact against their own model budget.

A fork inherits the parent middleware stack. Sharing the parent's
``DeferredSummarizationToolMiddleware`` made ``compact_conversation`` gate
eligibility on the parent model's context window, so a fork with a smaller
model silently refused to compact even when its own summarization middleware
would have accepted the same history.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from langchain.tools import ToolRuntime
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from octop_harness.agent import HarnessAgent
from octop_harness.config import HarnessAgentConfig, ModelConfig, ProviderConfig
from octop_harness.middleware.summarization_limits import DeferredSummarizationToolMiddleware

pytestmark = pytest.mark.filterwarnings("ignore:The feature `forked subagents` is in beta")

PARENT_WINDOW = 200_000
FORK_WINDOW = 16_000
REPORTED_TOKENS = 10_010


class _FakeChatModel(FakeListChatModel):
    """FakeListChatModel that tolerates tool binding like a chat model."""

    def bind_tools(self, tools: Any, **_kwargs: Any) -> _FakeChatModel:
        del tools
        return self


def _model(window: int, *responses: str) -> _FakeChatModel:
    model = _FakeChatModel(responses=list(responses) or ["SUMMARY"])
    object.__setattr__(model, "profile", {"max_input_tokens": window})
    return model


def _provider() -> ProviderConfig:
    return ProviderConfig(
        id="p",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        models=[ModelConfig(id="text", input=["text"])],
    )


def _build_agent(
    tmp_path: Path,
    parent: _FakeChatModel,
    *,
    fork: _FakeChatModel | None = None,
    subagents_auto_load: bool = True,
) -> HarnessAgent:
    spec: dict[str, Any] = {"name": "forker", "description": "forked helper", "mode": "fork"}
    if fork is not None:
        spec["model"] = fork
    cfg = HarnessAgentConfig(
        workspace_dir=tmp_path,
        backend={"type": "filesystem", "root_dir": str(tmp_path), "virtual_mode": True},
        providers=[_provider()],
        default_model="p/text",
        checkpointer=False,
        memory_enabled=False,
        rubric_enabled=False,
        web_search_tools=False,
        subagents_auto_load=subagents_auto_load,
        subagents=[spec],
    )
    with patch(
        "octop_harness.llm.factory.ChatModelFactory.get_chat_model",
        lambda _self, _ref, **_kw: parent,
    ):
        return HarnessAgent(cfg)


def _reported_usage_messages(model: _FakeChatModel) -> list[Any]:
    provider = model._get_ls_params()["ls_provider"]
    messages: list[Any] = []
    for i in range(6):
        messages.append(HumanMessage(content=f"user-{i} " + "x" * 4000))
        messages.append(AIMessage(content=f"assistant-{i} " + "y" * 4000))
    messages.append(
        AIMessage(
            content="latest",
            usage_metadata={"input_tokens": 10_000, "output_tokens": 10, "total_tokens": REPORTED_TOKENS},
            response_metadata={"model_provider": provider},
        )
    )
    return messages


def _runtime(messages: list[Any]) -> ToolRuntime[Any, Any]:
    return ToolRuntime(
        state={"messages": messages},
        context=None,
        config={},
        stream_writer=lambda _chunk: None,
        tool_call_id="call-fork-compact",
        store=None,
    )


def _fork_compact_mw(agent: HarnessAgent) -> DeferredSummarizationToolMiddleware:
    bindings = agent._fork_compact_bindings
    assert len(bindings) == 1
    return bindings[0][2]


@pytest.mark.parametrize("subagents_auto_load", [True, False])
def test_fork_compact_tool_binds_child_summarization(tmp_path: Path, subagents_auto_load: bool) -> None:
    parent = _model(PARENT_WINDOW, "PARENT")
    fork = _model(FORK_WINDOW, "FORK")
    agent = _build_agent(tmp_path, parent, fork=fork, subagents_auto_load=subagents_auto_load)
    try:
        compact_mw = _fork_compact_mw(agent)
        assert compact_mw is not agent._compact_tool_mw
        bound = compact_mw._bound_summarization
        assert bound is not None
        assert bound is not agent._summarization_mw
        assert bound.model is fork
        assert bound._get_profile_limits() == FORK_WINDOW
        # The parent graph keeps its own (larger) budget.
        assert agent._summarization_mw._get_profile_limits() == PARENT_WINDOW
    finally:
        agent.close()


@pytest.mark.asyncio
async def test_fork_manual_compact_uses_child_budget(tmp_path: Path) -> None:
    parent = _model(PARENT_WINDOW, "PARENT")
    fork = _model(FORK_WINDOW, "FORK-SUMMARY")
    agent = _build_agent(tmp_path, parent, fork=fork)
    try:
        messages = _reported_usage_messages(fork)
        compact_mw = _fork_compact_mw(agent)
        # 10,010 reported tokens are eligible for the 16k fork model but not
        # for the 200k parent model.
        assert compact_mw._is_eligible_for_compaction(messages) is True
        assert agent._compact_tool_mw._is_eligible_for_compaction(messages) is False

        result = await compact_mw._arun_compact(_runtime(messages))
        contents = [str(message.content) for message in result.update["messages"]]
        assert contents[0].startswith("Conversation compacted")

        parent_result = await agent._compact_tool_mw._arun_compact(_runtime(messages))
        assert "Nothing to compact yet" in str(parent_result.update["messages"][0].content)
    finally:
        agent.close()


def test_fork_without_explicit_model_keeps_parent_compact_tool(tmp_path: Path) -> None:
    """A fork without its own model shares the parent budget by design."""
    parent = _model(PARENT_WINDOW, "PARENT")
    agent = _build_agent(tmp_path, parent, subagents_auto_load=False)
    try:
        assert agent._fork_compact_bindings == []
    finally:
        agent.close()
