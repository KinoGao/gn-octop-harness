"""Unit tests for HashlineEditMiddleware (hash-anchored reading & editing)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from deepagents.backends.local_shell import LocalShellBackend
from deepagents.backends.utils import format_content_with_line_numbers
from deepagents.middleware.filesystem import EditFileSchema
from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command
from pydantic import BaseModel

from octop_harness.config import HarnessAgentConfig
from octop_harness.middleware.filesystem_guard import FilesystemGuardMiddleware
from octop_harness.middleware.hashline_edit import (
    HashlineEditMiddleware,
    _AnchorError,
    annotate_read_file_output,
    apply_hashline_edit,
    line_hash,
    parse_anchor,
)


def _tool_request(name: str, args: dict[str, Any], *, call_id: str = "call_1") -> ToolCallRequest:
    return ToolCallRequest(
        tool_call={"name": name, "args": args, "id": call_id, "type": "tool_call"},
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )


def _make_edit_tool() -> StructuredTool:
    def _noop(file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
        return f"edited:{file_path}:{old_string}->{new_string}:{replace_all}"

    return StructuredTool.from_function(
        func=_noop,
        name="edit_file",
        description="Edit a file.",
        args_schema=EditFileSchema,
    )


class _FakeModelRequest:
    def __init__(self, tools: list[Any]) -> None:
        self.tools = tools

    def override(self, **kwargs: Any) -> _FakeModelRequest:
        return _FakeModelRequest(tools=kwargs.get("tools", self.tools))


def test_line_hash_ignores_trailing_whitespace_but_keeps_indentation() -> None:
    assert line_hash("    return x") == line_hash("    return x   \t")
    assert line_hash("    return x") != line_hash("return x")
    assert len(line_hash("hello")) == 3


def test_parse_anchor_valid_and_invalid() -> None:
    assert parse_anchor(" 42#A7c ") == (42, "a7c")
    with pytest.raises(_AnchorError):
        parse_anchor("0#abc")
    with pytest.raises(_AnchorError):
        parse_anchor("42#xyz")
    with pytest.raises(_AnchorError):
        parse_anchor("42")


def test_annotate_read_file_output_handles_two_space_and_continuation_rows() -> None:
    raw = format_content_with_line_numbers("alpha\nbeta\ngamma\n", start_line=1)
    raw_with_cont = raw + "\n3.1  wrapped-continuation\n\n[harness] trailing note"
    annotated, guards = annotate_read_file_output(raw_with_cont)

    h1, h2, h3 = line_hash("alpha"), line_hash("beta"), line_hash("gamma")
    assert f"1#{h1}  alpha" in annotated
    assert f"2#{h2}  beta" in annotated
    assert f"3#{h3}  gamma" in annotated
    assert "3.1  wrapped-continuation" in annotated
    assert "[harness] trailing note" in annotated
    assert guards == {
        1: (h1, None, h2),
        2: (h2, h1, h3),
        3: (h3, h2, None),
    }


def test_apply_hashline_edit_modes_and_duplicate_lines() -> None:
    text = "def a():\n    return None\n\ndef b():\n    return None\n"
    h_ret = line_hash("    return None")

    # Replace only line 5 even though line 2 is byte-identical.
    res = apply_hashline_edit(
        text,
        start_anchor=f"5#{h_ret}",
        new_string="    return 42",
        edit_mode="replace",
    )
    assert res.updated_text == "def a():\n    return None\n\ndef b():\n    return 42\n"
    assert not res.relocated

    # Insert after line 1.
    h_a = line_hash("def a():")
    ins_after = apply_hashline_edit(
        text,
        start_anchor=f"1#{h_a}",
        new_string="    # added",
        edit_mode="insert_after",
    )
    assert ins_after.updated_text.splitlines()[1] == "    # added"

    # Insert before line 4.
    h_b = line_hash("def b():")
    ins_before = apply_hashline_edit(
        text,
        start_anchor=f"4#{h_b}",
        new_string="# before b",
        edit_mode="insert_before",
    )
    assert ins_before.updated_text.splitlines()[3] == "# before b"

    # Delete lines 4..5.
    deleted = apply_hashline_edit(
        text,
        start_anchor=f"4#{h_b}",
        end_anchor=f"5#{h_ret}",
        edit_mode="delete",
    )
    assert deleted.updated_text == "def a():\n    return None\n\n"


def test_apply_hashline_edit_relocates_shifted_anchor_with_neighbor_guard() -> None:
    original = "def first():\n    return 0\n\ndef second():\n    return 0\n"
    _, snapshot = annotate_read_file_output(format_content_with_line_numbers(original))

    # Simulate 2 new header lines inserted above -> lines shifted down by 2.
    shifted = "# header 1\n# header 2\n" + original
    h_ret = line_hash("    return 0")

    # Line 5 in the original snapshot had prev="def second():", next=None.
    # Even though "    return 0" appears twice, the neighbor guard uniquely
    # relocates 5#<hash> to line 7.
    outcome = apply_hashline_edit(
        shifted,
        start_anchor=f"5#{h_ret}",
        new_string="    return 99",
        snapshot=snapshot,
    )
    assert outcome.relocated is True
    assert outcome.start_line == 7
    assert outcome.updated_text.endswith("def second():\n    return 99\n")
    assert "def first():\n    return 0\n" in outcome.updated_text


def test_apply_hashline_edit_rejects_ambiguous_or_stale_anchors() -> None:
    text = "same\nsame\nsame\n"
    h_same = line_hash("same")
    with pytest.raises(_AnchorError, match="ambiguous"):
        apply_hashline_edit(text, start_anchor=f"9#{h_same}", new_string="x")

    with pytest.raises(_AnchorError, match="did not match"):
        apply_hashline_edit("hello\nworld\n", start_anchor="1#000", new_string="x")

    with pytest.raises(_AnchorError, match="Invalid range"):
        apply_hashline_edit(
            "one\ntwo\n",
            start_anchor=f"2#{line_hash('two')}",
            end_anchor=f"1#{line_hash('one')}",
            new_string="x",
        )


def test_apply_hashline_edit_preserves_crlf_and_no_trailing_newline() -> None:
    text = "first\r\nsecond\r\nthird"
    outcome = apply_hashline_edit(
        text,
        start_anchor=f"2#{line_hash('second')}",
        new_string="SECOND",
    )
    assert outcome.updated_text == "first\r\nSECOND\r\nthird"


def test_wrap_model_call_extends_edit_file_schema_and_preserves_base_dir(tmp_path: Path) -> None:
    backend = LocalShellBackend(root_dir=str(tmp_path), virtual_mode=True)
    guard = FilesystemGuardMiddleware()
    hashline = HashlineEditMiddleware(backend=backend)
    req = _FakeModelRequest(tools=[_make_edit_tool()])

    seen: list[Any] = []

    def final_handler(r: Any) -> Any:
        seen.append(r)
        return SimpleNamespace(result=[])

    # Run through FilesystemGuardMiddleware (adds base_dir) then HashlineEditMiddleware.
    guard.wrap_model_call(
        req,  # type: ignore[arg-type]
        lambda inner: hashline.wrap_model_call(inner, final_handler),
    )

    tool = seen[0].tools[0]
    schema = tool.args_schema
    assert issubclass(schema, BaseModel)
    assert {"file_path", "old_string", "new_string", "start_anchor", "end_anchor", "edit_mode", "base_dir"} <= set(
        schema.model_fields
    )
    assert "start_anchor" in tool.description


@pytest.mark.asyncio
async def test_middleware_async_read_and_hash_edit_round_trip(tmp_path: Path) -> None:
    target = tmp_path / "notes.md"
    target.write_text("# Title\n\nline one\nline two\n", encoding="utf-8")
    backend = LocalShellBackend(root_dir=str(tmp_path), virtual_mode=True)
    mw = HashlineEditMiddleware(backend=backend)

    # 1. read_file is annotated with <line>#<hash>.
    read_req = _tool_request("read_file", {"file_path": "/notes.md"}, call_id="r1")
    raw_read = format_content_with_line_numbers(target.read_text(encoding="utf-8"))

    async def read_handler(_r: ToolCallRequest) -> ToolMessage:
        return ToolMessage(content=raw_read, name="read_file", tool_call_id="r1")

    read_msg = await mw.awrap_tool_call(read_req, read_handler)
    assert isinstance(read_msg, ToolMessage)
    h_one = line_hash("line one")
    h_two = line_hash("line two")
    assert f"3#{h_one}  line one" in str(read_msg.content)
    assert f"4#{h_two}  line two" in str(read_msg.content)

    # 2. Hash-anchored multi-line edit succeeds without calling downstream old_string handler.
    called_downstream = False

    async def edit_handler(_r: ToolCallRequest) -> ToolMessage:
        nonlocal called_downstream
        called_downstream = True
        return ToolMessage(content="downstream", name="edit_file", tool_call_id="e1")

    edit_req = _tool_request(
        "edit_file",
        {
            "file_path": "/notes.md",
            "start_anchor": f"3#{h_one}",
            "end_anchor": f"4#{h_two}",
            "new_string": "updated one\nupdated two\nupdated three",
        },
        call_id="e1",
    )
    edit_msg = await mw.awrap_tool_call(edit_req, edit_handler)
    assert isinstance(edit_msg, ToolMessage)
    assert edit_msg.status != "error"
    assert not called_downstream
    assert target.read_text(encoding="utf-8") == "# Title\n\nupdated one\nupdated two\nupdated three\n"


def test_middleware_standard_old_string_edit_passes_through_cleanly(tmp_path: Path) -> None:
    backend = LocalShellBackend(root_dir=str(tmp_path), virtual_mode=True)
    mw = HashlineEditMiddleware(backend=backend)
    seen_args: list[dict[str, Any]] = []

    def edit_handler(r: ToolCallRequest) -> ToolMessage:
        seen_args.append(dict(r.tool_call["args"]))
        return ToolMessage(content="ok", name="edit_file", tool_call_id="e2")

    req = _tool_request(
        "edit_file",
        {
            "file_path": "/a.txt",
            "old_string": "foo",
            "new_string": "bar",
            "start_anchor": None,
            "end_anchor": None,
            "edit_mode": "replace",
        },
        call_id="e2",
    )
    msg = mw.wrap_tool_call(req, edit_handler)
    assert isinstance(msg, ToolMessage)
    assert msg.content == "ok"
    assert seen_args == [{"file_path": "/a.txt", "old_string": "foo", "new_string": "bar"}]


def test_middleware_end_anchor_without_start_anchor_returns_error(tmp_path: Path) -> None:
    backend = LocalShellBackend(root_dir=str(tmp_path), virtual_mode=True)
    mw = HashlineEditMiddleware(backend=backend)
    req = _tool_request("edit_file", {"file_path": "/a.txt", "end_anchor": "2#abc", "new_string": "x"})
    msg = mw.wrap_tool_call(req, lambda _r: ToolMessage(content="never", name="edit_file", tool_call_id="call_1"))
    assert isinstance(msg, ToolMessage)
    assert msg.status == "error"
    assert "start_anchor" in str(msg.content)


def test_middleware_annotates_command_wrapped_read_result(tmp_path: Path) -> None:
    backend = LocalShellBackend(root_dir=str(tmp_path), virtual_mode=True)
    mw = HashlineEditMiddleware(backend=backend)
    req = _tool_request("read_file", {"file_path": "/c.py"}, call_id="r2")
    raw = format_content_with_line_numbers("x = 1\n")

    def handler(_r: ToolCallRequest) -> Command[Any]:
        return Command(update={"messages": [ToolMessage(content=raw, name="read_file", tool_call_id="r2")]})

    result = mw.wrap_tool_call(req, handler)
    assert isinstance(result, Command)
    assert isinstance(result.update, dict)
    msg = result.update["messages"][0]
    assert f"1#{line_hash('x = 1')}  x = 1" in str(msg.content)


def test_config_hashline_edit_enabled_defaults_false_and_round_trips() -> None:
    cfg = HarnessAgentConfig()
    assert cfg.hashline_edit_enabled is False
    data = cfg.to_dict()
    assert data["hashline_edit_enabled"] is False

    enabled_cfg = HarnessAgentConfig.from_dict({**data, "hashline_edit_enabled": True})
    assert enabled_cfg.hashline_edit_enabled is True

    with pytest.raises(ValueError, match="hashline_edit_enabled"):
        HarnessAgentConfig(hashline_edit_enabled="yes")  # type: ignore[arg-type]


def test_agent_mounts_hashline_middleware_only_when_enabled(tmp_path: Path) -> None:
    from octop_harness.agent import HarnessAgent
    from octop_harness.config import ModelConfig, ProviderConfig

    provider = ProviderConfig(
        id="openai",
        name="openai",
        base_url="https://api.openai.com/v1",
        api_key="sk-test",
        models=[ModelConfig(id="gpt-4o-mini")],
    )
    cfg_off = HarnessAgentConfig(
        workspace_dir=tmp_path / "off",
        providers=[provider],
        memory_enabled=False,
        checkpointer=False,
    )
    cfg_on = HarnessAgentConfig(
        workspace_dir=tmp_path / "on",
        providers=[provider],
        memory_enabled=False,
        checkpointer=False,
        hashline_edit_enabled=True,
    )

    agent_off = HarnessAgent(cfg_off)
    try:
        assert not any(isinstance(mw, HashlineEditMiddleware) for mw in agent_off._build_middleware())
    finally:
        agent_off.close()

    agent_on = HarnessAgent(cfg_on)
    try:
        assert any(isinstance(mw, HashlineEditMiddleware) for mw in agent_on._build_middleware())
    finally:
        agent_on.close()
