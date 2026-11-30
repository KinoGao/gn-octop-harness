"""Recall dedupe must only trust recall snapshots the model can still see.

Summarization keeps every raw message in graph state and projects the
model-visible history at model-call time (summary + preserved tail). Dedupe
scanning raw state therefore suppresses hits that were already compacted out
of the request. These tests pin the projection-aware behavior.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai.chat_models.base import _convert_message_to_dict
from langgraph.checkpoint.memory import InMemorySaver

from octop_harness.middleware.memory import MemoryMiddleware
from octop_harness.middleware.memory_recall import (
    RECALL_SNAPSHOT_KEY,
    deduplicate_recalled_text,
    replay_recall_snapshots,
    stamp_recall_snapshot,
    visible_prior_messages,
)

SHARED = "- Project codename is BLUEBIRD."
VISIBLE = "- Earlier topic was unchanged."
FRESH = "- Deploy target is staging-app."


class _RecallService:
    def __init__(self, rendered: str = f"## Memories\n{SHARED}\n{FRESH}") -> None:
        self.rendered = rendered
        self.queries: list[str] = []

    def recall(self, query: str, **kwargs: Any) -> Any:
        self.queries.append(query)
        return SimpleNamespace(rendered=self.rendered)


def _middleware(service: Any) -> MemoryMiddleware:
    return MemoryMiddleware(service=service, capture_enabled=False, jsonl_enabled=False)


def _runtime() -> MagicMock:
    runtime = MagicMock()
    runtime.config = {"configurable": {"thread_id": "dedupe", "session_id": "dedupe"}}
    return runtime


def _event(cutoff_index: int, cutoff_message_id: str | None = None) -> dict[str, Any]:
    return {
        "cutoff_index": cutoff_index,
        "cutoff_message_id": cutoff_message_id,
        "summary_message": HumanMessage("summary", additional_kwargs={"lc_source": "summarization"}),
        "file_path": None,
    }


def _history() -> list[BaseMessage]:
    """u1's SHARED snapshot is compacted away; u2's VISIBLE snapshot stays."""
    return [
        stamp_recall_snapshot(HumanMessage("first question", id="u1"), SHARED),
        AIMessage("first answer", id="a1"),
        stamp_recall_snapshot(HumanMessage("second question", id="u2"), VISIBLE),
        AIMessage("second answer", id="a2"),
    ]


def _recalled_content(update: dict[str, Any] | None) -> str:
    assert update is not None
    stamped = update["messages"][-1]
    assert isinstance(stamped, HumanMessage)
    replayed = replay_recall_snapshots([stamped])[0]
    return str(replayed.content)


def test_hit_suppressed_only_by_compacted_snapshot_is_kept() -> None:
    """Raw state still holds u1, but the model only sees summary + u2 onward."""
    service = _RecallService()
    mw = _middleware(service)
    state = {
        "messages": [*_history(), HumanMessage("third question", id="u3")],
        "_summarization_event": _event(cutoff_index=2, cutoff_message_id="u2"),
    }
    content = _recalled_content(mw.before_model(state, _runtime()))
    # u1 is no longer model-visible, so its recalled fact must be injected again.
    assert SHARED in content
    assert FRESH in content
    assert service.queries == ["third question"]


def test_hit_matching_a_visible_snapshot_is_still_deduped() -> None:
    """u2 is inside the preserved tail, so its recalled lines stay suppressed."""
    service = _RecallService(f"## Memories\n{SHARED}\n{VISIBLE}\n{FRESH}")
    mw = _middleware(service)
    state = {
        "messages": [*_history(), HumanMessage("third question", id="u3")],
        "_summarization_event": _event(cutoff_index=2, cutoff_message_id="u2"),
    }
    content = _recalled_content(mw.before_model(state, _runtime()))
    # u1 is hidden -> its line returns; u2 is visible -> its line stays deduped.
    assert SHARED in content
    assert VISIBLE not in content
    assert FRESH in content


def test_without_compaction_dedupe_keeps_its_full_history_behavior() -> None:
    """No summarization event: every state message is model-visible as before."""
    service = _RecallService()
    mw = _middleware(service)
    state = {"messages": [*_history(), HumanMessage("third question", id="u3")]}
    content = _recalled_content(mw.before_model(state, _runtime()))
    assert SHARED not in content
    assert FRESH in content


def test_stale_index_is_resolved_by_cutoff_message_id() -> None:
    """When earlier messages were dropped, the id wins over the stored index."""
    service = _RecallService(f"## Memories\n{SHARED}\n{VISIBLE}\n{FRESH}")
    mw = _middleware(service)
    state = {
        "messages": [*_history(), HumanMessage("third question", id="u3")],
        "_summarization_event": _event(cutoff_index=99, cutoff_message_id="u2"),
    }
    content = _recalled_content(mw.before_model(state, _runtime()))
    assert SHARED in content
    assert VISIBLE not in content
    assert FRESH in content


def test_unresolvable_event_keeps_hits() -> None:
    """Visibility cannot be proven: keep the fact rather than risk losing it."""
    service = _RecallService()
    mw = _middleware(service)
    for event in ({"cutoff_index": "three"}, {"cutoff_index": True}, "corrupt"):
        state = {
            "messages": [*_history(), HumanMessage("third question", id="u3")],
            "_summarization_event": event,
        }
        content = _recalled_content(mw.before_model(state, _runtime()))
        assert SHARED in content
        assert FRESH in content


@pytest.mark.asyncio
async def test_async_hook_uses_the_same_visibility_projection() -> None:
    service = _RecallService()
    mw = _middleware(service)
    state = {
        "messages": [*_history(), HumanMessage("third question", id="u3")],
        "_summarization_event": _event(cutoff_index=2, cutoff_message_id="u2"),
    }
    content = _recalled_content(await mw.abefore_model(state, _runtime()))
    assert SHARED in content
    assert FRESH in content


def test_visible_prior_messages_helper_projects_prefix_without_copy() -> None:
    history = _history()
    assert visible_prior_messages(history, {}) is history
    visible = visible_prior_messages(history, {"_summarization_event": _event(2, "u2")})
    assert visible == history[2:]
    assert visible_prior_messages(history, {"_summarization_event": {"cutoff_index": None}}) is None
    # An event cutoff past the list leaves no raw message visible.
    assert visible_prior_messages(history, {"_summarization_event": _event(99, None)}) == []


def test_deduplicate_helper_unchanged_for_explicit_visible_snapshot() -> None:
    prior = stamp_recall_snapshot(HumanMessage("old", id="u1"), SHARED)
    assert deduplicate_recalled_text(f"## Memories\n{SHARED}\n{FRESH}", [prior]) == f"## Memories\n{FRESH}"


class _DedupeModel(FakeMessagesListChatModel):
    """Answer turns normally; return a fixed summary for compaction calls."""

    wire_requests: list[list[dict[str, Any]]] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> _DedupeModel:
        return self

    @staticmethod
    def _is_summary_call(messages: list[BaseMessage]) -> bool:
        # ``_format_summary_prompt`` sends one HumanMessage beginning with the
        # extraction role. Normal model calls never carry that prompt (their
        # post-compaction summary message is a different string).
        first = str(messages[0].content).lstrip() if messages else ""
        return len(messages) == 1 and first.startswith("<role>\nContext Extraction Assistant")

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        if self._is_summary_call(list(messages)):
            return ChatResult(generations=[ChatGeneration(message=AIMessage("summary of earlier turns"))])
        self.wire_requests.append(deepcopy([_convert_message_to_dict(message) for message in messages]))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def test_real_summarization_projection_keeps_the_compacted_fact(tmp_path: Path) -> None:
    """End-to-end with real DeepAgents summarization and an in-memory checkpointer."""
    from deepagents.backends import FilesystemBackend
    from deepagents.middleware.summarization import SummarizationMiddleware

    service = _RecallService()
    model = _DedupeModel(responses=[AIMessage("answer one"), AIMessage("answer two"), AIMessage("answer three")])
    model.wire_requests = []
    summarization = SummarizationMiddleware(
        model=model,
        backend=FilesystemBackend(root_dir=tmp_path),
        trigger=("messages", 3),
        keep=("messages", 1),
    )
    graph = create_agent(
        model,
        middleware=[summarization, _middleware(service)],
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "dedupe-e2e"}}

    graph.invoke({"messages": [HumanMessage("first question")]}, config=config)
    assert SHARED in model.wire_requests[-1][-1]["content"]

    # This model call compacts u1 away; u1's snapshot is still in raw state.
    graph.invoke({"messages": [HumanMessage("second question")]}, config=config)
    state = graph.get_state(config).values
    assert state["_summarization_event"]["cutoff_index"] >= 2
    assert SHARED not in model.wire_requests[-1][-1]["content"]

    graph.invoke({"messages": [HumanMessage("third question")]}, config=config)
    # u1 is compacted out of the request, so the hit must come back for u3.
    last_wire = model.wire_requests[-1]
    assert "third question" in last_wire[-1]["content"]
    assert "first question" not in str(last_wire)  # u1 is really out of the request
    assert SHARED in last_wire[-1]["content"]
    assert FRESH in last_wire[-1]["content"]
    # The raw checkpoint still holds u1; dedupe did not mutate history.
    raw = graph.get_state(config).values["messages"]
    assert RECALL_SNAPSHOT_KEY in raw[0].additional_kwargs
    assert raw[0].content == "first question"
