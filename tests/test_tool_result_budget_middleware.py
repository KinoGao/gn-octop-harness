"""Tests for ``ToolResultBudgetMiddleware``."""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.prebuilt.tool_node import ToolCallRequest

from octop_harness.backends.workspace import BackendWorkspace
from octop_harness.context_usage import estimate_tokens
from octop_harness.middleware.tool_result_budget import (
    DEFAULT_MAX_TOKENS,
    ToolResultBudgetMiddleware,
    _safe_stem,
    _summary_marker,
    _truncate_head_tail,
)


@pytest.fixture
def workspace(tmp_path: Path) -> BackendWorkspace:
    from deepagents.backends import FilesystemBackend

    backend = FilesystemBackend(root_dir=str(tmp_path), virtual_mode=False)
    return BackendWorkspace(backend, tmp_path)


def _request(*, tool: str = "web_fetch", call_id: str = "call-1") -> ToolCallRequest:
    return ToolCallRequest(
        tool_call={"name": tool, "args": {}, "id": call_id, "type": "tool_call"},
        tool=None,  # type: ignore[arg-type]
        state={},  # type: ignore[arg-type]
        runtime=None,  # type: ignore[arg-type]
    )


async def _run(
    mw: ToolResultBudgetMiddleware,
    *,
    content: str,
    tool: str = "web_fetch",
    call_id: str = "call-1",
) -> ToolMessage:
    handler = AsyncMock(return_value=ToolMessage(content=content, tool_call_id=call_id))
    result = await mw.awrap_tool_call(_request(tool=tool, call_id=call_id), handler)
    assert isinstance(result, ToolMessage)
    return result


@contextmanager
def _thread_config(thread_id: str) -> Iterator[None]:
    """Publish a runnable config so ``get_config()`` sees a thread id."""
    token = var_child_runnable_config.set({"configurable": {"thread_id": thread_id}})
    try:
        yield
    finally:
        var_child_runnable_config.reset(token)


_SPILL_REF_RE = re.compile(r"[^\s;\[\]]+\.txt")


def _referenced_spill_paths(text: str) -> list[str]:
    """Workspace-relative spill paths named by a marker (deduplicated)."""
    return list(dict.fromkeys(_SPILL_REF_RE.findall(text)))


def _assert_referenced_spills_exist(text: str, root: Path) -> list[Path]:
    paths = [root / rel for rel in _referenced_spill_paths(text)]
    for path in paths:
        assert path.is_file(), f"marker names a spill path that does not exist: {path}"
    return paths


@pytest.mark.asyncio
async def test_small_result_is_untouched() -> None:
    mw = ToolResultBudgetMiddleware(max_tokens=DEFAULT_MAX_TOKENS)
    body = "short output"
    result = await _run(mw, content=body)
    assert result.content == body


@pytest.mark.asyncio
async def test_disabled_budget_keeps_everything() -> None:
    mw = ToolResultBudgetMiddleware(max_tokens=0)
    body = "x" * 200_000
    result = await _run(mw, content=body)
    assert result.content == body


@pytest.mark.asyncio
async def test_block_content_is_left_alone() -> None:
    """Binary/structured blocks belong to MediaOffloadMiddleware, not here."""
    mw = ToolResultBudgetMiddleware(max_tokens=10)
    blocks: list[dict[str, Any]] = [{"type": "image", "base64": "A" * 50_000}]
    handler = AsyncMock(return_value=ToolMessage(content=blocks, tool_call_id="call-1"))
    result = await mw.awrap_tool_call(_request(), handler)
    assert isinstance(result, ToolMessage)
    assert result.content == blocks


@pytest.mark.asyncio
async def test_oversized_result_is_truncated_to_budget() -> None:
    mw = ToolResultBudgetMiddleware(max_tokens=500)
    body = "".join(f"line {i:05d} payload\n" for i in range(20_000))
    result = await _run(mw, content=body)

    assert isinstance(result.content, str)
    assert estimate_tokens(result.content) <= 500
    assert "output truncated by the harness" in result.content


def test_sync_wrap_tool_call_truncates_oversized_result() -> None:
    mw = ToolResultBudgetMiddleware(max_tokens=300)
    body = "line payload\n" * 10_000
    result = mw.wrap_tool_call(_request(), lambda _r: ToolMessage(content=body, tool_call_id="call-1"))

    assert isinstance(result, ToolMessage)
    assert isinstance(result.content, str)
    assert estimate_tokens(result.content) <= 300
    assert "output truncated by the harness" in result.content


@pytest.mark.asyncio
async def test_head_and_tail_survive_the_cut() -> None:
    """The failure message at the end must survive; a prefix cut would hide it."""
    mw = ToolResultBudgetMiddleware(max_tokens=500)
    head = "HEAD-MARKER\n"
    tail = "\nTAIL-MARKER: Traceback (most recent call last)"
    middle = "filler " * 40_000
    result = await _run(mw, content=f"{head}{middle}{tail}")

    assert isinstance(result.content, str)
    assert result.content.startswith("HEAD-MARKER")
    assert result.content.endswith(tail.strip())
    assert "omitted" in result.content


@pytest.mark.asyncio
async def test_marker_reports_omitted_size() -> None:
    mw = ToolResultBudgetMiddleware(max_tokens=200)
    result = await _run(mw, content="z" * 100_000)

    assert isinstance(result.content, str)
    assert "characters" in result.content
    assert "tokens omitted" in result.content


@pytest.mark.asyncio
async def test_metadata_of_the_tool_message_is_preserved() -> None:
    mw = ToolResultBudgetMiddleware(max_tokens=100)
    original = ToolMessage(
        content="y" * 50_000,
        tool_call_id="call-9",
        name="web_fetch",
        status="error",
    )
    handler = AsyncMock(return_value=original)
    result = await mw.awrap_tool_call(_request(call_id="call-9"), handler)

    assert isinstance(result, ToolMessage)
    assert result.tool_call_id == "call-9"
    assert result.name == "web_fetch"
    assert result.status == "error"


@pytest.mark.asyncio
async def test_spill_writes_full_text_and_points_at_it(workspace: BackendWorkspace, tmp_path: Path) -> None:
    mw = ToolResultBudgetMiddleware(max_tokens=200, spill_dir=".tool-outputs", workspace=workspace)
    body = "".join(f"row {i}\n" for i in range(5_000))
    result = await _run(mw, content=body, tool="web_fetch", call_id="call-1")

    assert isinstance(result.content, str)
    spilled = sorted((tmp_path / ".tool-outputs").glob("*.txt"))
    assert len(spilled) == 1
    assert spilled[0].read_text(encoding="utf-8") == body
    assert spilled[0].relative_to(tmp_path).as_posix() in result.content


@pytest.mark.asyncio
async def test_spill_paths_are_scoped_per_thread(workspace: BackendWorkspace, tmp_path: Path) -> None:
    """The same tool_call_id in two threads must not overwrite one spill."""
    mw = ToolResultBudgetMiddleware(max_tokens=50, spill_dir=".tool-outputs", workspace=workspace)
    body_a = "A" * 4_000
    body_b = "B" * 4_000
    with _thread_config("thread-a"):
        result_a = await _run(mw, content=body_a, tool="web_fetch", call_id="call-same")
    with _thread_config("thread-b"):
        result_b = await _run(mw, content=body_b, tool="web_fetch", call_id="call-same")

    spill_dir = tmp_path / ".tool-outputs"
    spilled = sorted(spill_dir.glob("*.txt"))
    assert len(spilled) == 2
    assert sorted(p.read_text(encoding="utf-8") for p in spilled) == sorted([body_a, body_b])
    ref_a = _assert_referenced_spills_exist(str(result_a.content), tmp_path)
    ref_b = _assert_referenced_spills_exist(str(result_b.content), tmp_path)
    assert len(ref_a) == len(ref_b) == 1
    assert ref_a[0].name != ref_b[0].name
    assert ref_a[0].name.startswith("tthread-a-") and ref_b[0].name.startswith("tthread-b-")


def test_sync_spill_uses_the_same_thread_scope(workspace: BackendWorkspace, tmp_path: Path) -> None:
    mw = ToolResultBudgetMiddleware(max_tokens=50, spill_dir=".tool-outputs", workspace=workspace)
    body = "S" * 4_000
    with _thread_config("thread-sync"):
        result = mw.wrap_tool_call(
            _request(call_id="call-sync"),
            lambda _r: ToolMessage(content=body, tool_call_id="call-sync"),
        )

    assert isinstance(result, ToolMessage)
    paths = _assert_referenced_spills_exist(str(result.content), tmp_path)
    assert len(paths) == 1
    assert paths[0].name.startswith("tthread-sync-web_fetch-call-sync-")
    assert paths[0].read_text(encoding="utf-8") == body


@pytest.mark.asyncio
async def test_spill_paths_do_not_collide_between_middleware_instances(
    workspace: BackendWorkspace, tmp_path: Path
) -> None:
    body_a = "A" * 4_000
    body_b = "B" * 4_000
    mw_a = ToolResultBudgetMiddleware(max_tokens=50, spill_dir=".tool-outputs", workspace=workspace)
    mw_b = ToolResultBudgetMiddleware(max_tokens=50, spill_dir=".tool-outputs", workspace=workspace)
    await _run(mw_a, content=body_a, tool="web_fetch", call_id="call-same")
    await _run(mw_b, content=body_b, tool="web_fetch", call_id="call-same")

    spilled = sorted((tmp_path / ".tool-outputs").glob("*.txt"))
    assert len(spilled) == 2
    assert spilled[0].name != spilled[1].name
    assert sorted(p.read_text(encoding="utf-8") for p in spilled) == sorted([body_a, body_b])


@pytest.mark.asyncio
async def test_long_names_do_not_truncate_call_id_away(workspace: BackendWorkspace, tmp_path: Path) -> None:
    """A 26-char thread id + 66-char tool name used to push the call id off the stem."""
    thread_id = "01J" + "A" * 23
    tool_name = "mcp_" + "t" * 62
    mw = ToolResultBudgetMiddleware(max_tokens=50, spill_dir=".tool-outputs", workspace=workspace)
    body_a = "A" * 4_000
    body_b = "B" * 4_000
    with _thread_config(thread_id):
        result_a = await _run(mw, content=body_a, tool=tool_name, call_id="call-one")
        result_b = await _run(mw, content=body_b, tool=tool_name, call_id="call-two")

    spilled = sorted((tmp_path / ".tool-outputs").glob("*.txt"))
    assert len(spilled) == 2
    assert sorted(p.read_text(encoding="utf-8") for p in spilled) == sorted([body_a, body_b])
    refs_a = _assert_referenced_spills_exist(str(result_a.content), tmp_path)
    refs_b = _assert_referenced_spills_exist(str(result_b.content), tmp_path)
    assert refs_a and refs_b and refs_a[0] != refs_b[0]


@pytest.mark.asyncio
async def test_same_thread_different_instances_do_not_collide(workspace: BackendWorkspace, tmp_path: Path) -> None:
    body_a = "A" * 4_000
    body_b = "B" * 4_000
    mw_a = ToolResultBudgetMiddleware(max_tokens=50, spill_dir=".tool-outputs", workspace=workspace)
    mw_b = ToolResultBudgetMiddleware(max_tokens=50, spill_dir=".tool-outputs", workspace=workspace)
    with _thread_config("thread-shared"):
        await _run(mw_a, content=body_a, tool="web_fetch", call_id="call-same")
        await _run(mw_b, content=body_b, tool="web_fetch", call_id="call-same")

    spilled = sorted((tmp_path / ".tool-outputs").glob("*.txt"))
    assert len(spilled) == 2
    assert spilled[0].name != spilled[1].name
    assert sorted(p.read_text(encoding="utf-8") for p in spilled) == sorted([body_a, body_b])


@pytest.mark.asyncio
async def test_sanitized_name_collisions_do_not_collide(workspace: BackendWorkspace, tmp_path: Path) -> None:
    """Different raw ids that normalize to the same readable stem get distinct hashes."""
    mw = ToolResultBudgetMiddleware(max_tokens=50, spill_dir=".tool-outputs", workspace=workspace)
    bodies = [ch * 4_000 for ch in "ABCD"]
    with _thread_config("thread/a"):
        await _run(mw, content=bodies[0], tool="mcp/foo", call_id="call-1")
    with _thread_config("thread:a"):
        await _run(mw, content=bodies[1], tool="mcp/foo", call_id="call-1")
    with _thread_config("thread-x"):
        await _run(mw, content=bodies[2], tool="mcp/foo", call_id="call-2")
        await _run(mw, content=bodies[3], tool="mcp:foo", call_id="call-2")
    with _thread_config("thread-y"):
        await _run(mw, content="E" * 4_000, tool="web_fetch", call_id="call/3")
        await _run(mw, content="F" * 4_000, tool="web_fetch", call_id="call:3")

    spilled = sorted((tmp_path / ".tool-outputs").glob("*.txt"))
    expected = sorted([*bodies, "E" * 4_000, "F" * 4_000])
    assert len(spilled) == 6
    assert sorted(p.read_text(encoding="utf-8") for p in spilled) == expected


@pytest.mark.asyncio
async def test_spill_failure_does_not_break_the_tool_call(tmp_path: Path) -> None:
    """A read-only or unwritable workspace must not turn into a failed turn."""

    class _Broken:
        def write_text(self, *_args: Any, **_kwargs: Any) -> None:
            raise OSError("read-only")

    mw = ToolResultBudgetMiddleware(max_tokens=100, spill_dir=".tool-outputs", workspace=_Broken())
    result = await _run(mw, content="q" * 50_000)

    assert isinstance(result.content, str)
    assert "output truncated by the harness" in result.content


@pytest.mark.asyncio
async def test_empty_spill_dir_drops_the_middle_silently() -> None:
    mw = ToolResultBudgetMiddleware(max_tokens=100, spill_dir="", workspace=None)
    result = await _run(mw, content="w" * 50_000)

    assert isinstance(result.content, str)
    assert "full output:" not in result.content


def test_truncate_head_tail_handles_utf8_and_short_budget() -> None:
    text = "项目助手" * 20_000
    out = _truncate_head_tail(text, max_tokens=20, original_tokens=20_000, spill_path=None)
    assert out
    assert "omitted" in out


def test_budget_truncates_tool_message_inside_command() -> None:
    from langgraph.types import Command

    mw = ToolResultBudgetMiddleware(max_tokens=100)
    huge = "A" * 5000 + "B" * 5000
    cmd = Command(
        update={
            "messages": [ToolMessage(content=huge, tool_call_id="c-cmd")],
            "tool_observations": {"c-cmd": {"outcome": "success"}},
        }
    )
    req = _request(tool="web_fetch", call_id="c-cmd")
    out = mw.wrap_tool_call(req, lambda _r: cmd)
    assert isinstance(out, Command)
    assert out.update is not None
    assert out.update["tool_observations"] == {"c-cmd": {"outcome": "success"}}
    msg = out.update["messages"][0]
    assert isinstance(msg, ToolMessage)
    assert "omitted" in msg.content
    assert len(msg.content) < len(huge)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("web_fetch-call-1", "web_fetch-call-1"),
        ("mcp/foo bar:1", "mcp-foo-bar-1"),
        ("///", "tool-output"),
    ],
)
def test_safe_stem(raw: str, expected: str) -> None:
    assert _safe_stem(raw) == expected


@pytest.mark.asyncio
async def test_list_text_blocks_are_truncated_while_media_blocks_survive() -> None:
    mw = ToolResultBudgetMiddleware(max_tokens=100)
    image_block: dict[str, Any] = {"type": "image", "base64": "A" * 50_000}
    audio_block: dict[str, Any] = {"type": "audio", "data": "B" * 20_000}
    huge_text = "HEAD-START\n" + ("payload " * 20_000) + "\nTAIL-END"
    blocks: list[dict[str, Any]] = [
        image_block,
        {"type": "text", "text": huge_text, "annotations": [{"kind": "note"}]},
        audio_block,
    ]
    handler = AsyncMock(return_value=ToolMessage(content=blocks, tool_call_id="call-list"))
    result = await mw.awrap_tool_call(_request(tool="mcp_fetch", call_id="call-list"), handler)

    assert isinstance(result, ToolMessage)
    assert isinstance(result.content, list)
    assert len(result.content) == 3
    assert result.content[0] == image_block
    assert result.content[2] == audio_block
    text_block = result.content[1]
    assert isinstance(text_block, dict)
    assert text_block["type"] == "text"
    assert text_block["annotations"] == [{"kind": "note"}]
    assert estimate_tokens(text_block["text"]) <= 100
    assert text_block["text"].startswith("HEAD-START")
    assert text_block["text"].endswith("TAIL-END")
    assert "omitted" in text_block["text"]


@pytest.mark.asyncio
async def test_small_list_result_is_untouched() -> None:
    mw = ToolResultBudgetMiddleware(max_tokens=100)
    blocks: list[dict[str, Any]] = [
        {"type": "text", "text": "first"},
        {"type": "image", "base64": "A" * 50_000},
        {"type": "text", "text": "second"},
    ]
    handler = AsyncMock(return_value=ToolMessage(content=blocks, tool_call_id="call-small"))
    result = await mw.awrap_tool_call(_request(call_id="call-small"), handler)

    assert isinstance(result, ToolMessage)
    assert result.content == blocks


@pytest.mark.asyncio
async def test_many_small_text_blocks_cannot_exceed_total_budget() -> None:
    """Each block fits a fair share, but the list total must still be capped."""
    mw = ToolResultBudgetMiddleware(max_tokens=50)
    blocks = [{"type": "text", "text": "x"} for _ in range(100)]
    handler = AsyncMock(return_value=ToolMessage(content=blocks, tool_call_id="call-many"))
    result = await mw.awrap_tool_call(_request(call_id="call-many"), handler)

    assert isinstance(result.content, list)
    assert len(result.content) == 100
    total = sum(
        estimate_tokens(block["text"])
        for block in result.content
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
    )
    assert total <= 50


@pytest.mark.asyncio
@pytest.mark.parametrize("max_tokens", [10, 50])
async def test_zero_quota_blocks_keep_a_summary_marker(max_tokens: int) -> None:
    """Cleared blocks must not vanish silently: one short marker survives."""
    mw = ToolResultBudgetMiddleware(max_tokens=max_tokens)
    blocks = [{"type": "text", "text": "x"} for _ in range(100)]
    handler = AsyncMock(return_value=ToolMessage(content=blocks, tool_call_id="call-many"))
    result = await mw.awrap_tool_call(_request(call_id="call-many"), handler)

    assert isinstance(result.content, list)
    texts = [
        block["text"]
        for block in result.content
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
    ]
    assert sum(estimate_tokens(text) for text in texts) <= max_tokens
    assert any("omitted" in text for text in texts), "zero-quota blocks were cleared without a marker"


@pytest.mark.asyncio
async def test_zero_quota_summary_marker_only_names_existing_spills(
    workspace: BackendWorkspace, tmp_path: Path
) -> None:
    mw = ToolResultBudgetMiddleware(max_tokens=50, spill_dir=".tool-outputs", workspace=workspace)
    blocks = [{"type": "text", "text": "x"} for _ in range(100)]
    handler = AsyncMock(return_value=ToolMessage(content=blocks, tool_call_id="call-many"))
    result = await mw.awrap_tool_call(_request(call_id="call-many"), handler)

    assert isinstance(result.content, list)
    texts = [
        block["text"]
        for block in result.content
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
    ]
    assert sum(estimate_tokens(text) for text in texts) <= 50
    assert any("omitted" in text for text in texts)
    for text in texts:
        _assert_referenced_spills_exist(text, tmp_path)
    spilled = sorted((tmp_path / ".tool-outputs").glob("*.txt"))
    assert len(spilled) == 1
    spilled_text = spilled[0].read_text(encoding="utf-8")
    assert set(spilled_text) <= {"x", "\n"}
    counts = [int(match) for text in texts if "omitted" in text for match in re.findall(r"(\d+) blocks", text)]
    if counts:
        assert spilled_text.count("x") == counts[0]


def test_summary_marker_includes_complete_spill_path_when_it_fits() -> None:
    path = ".tool-outputs/m0000000000-web_fetch-call-1-0123456789ab.txt"
    marker = _summary_marker(80, 80, path, 50)
    assert "omitted" in marker
    assert path in marker


@pytest.mark.asyncio
async def test_small_list_blocks_are_kept_while_large_blocks_are_cut() -> None:
    mw = ToolResultBudgetMiddleware(max_tokens=100)
    small = {"type": "text", "text": "tiny note"}
    huge = {"type": "text", "text": "HEAD\n" + ("payload " * 20_000) + "\nTAIL"}
    handler = AsyncMock(return_value=ToolMessage(content=[small, huge], tool_call_id="call-mixed"))
    result = await mw.awrap_tool_call(_request(call_id="call-mixed"), handler)

    assert isinstance(result.content, list)
    assert result.content[0] == small
    cut = result.content[1]
    assert isinstance(cut, dict)
    assert cut["text"].startswith("HEAD")
    assert cut["text"].endswith("TAIL")
    assert "omitted" in cut["text"]
    total = estimate_tokens(result.content[0]["text"]) + estimate_tokens(cut["text"])
    assert total <= 100


@pytest.mark.asyncio
async def test_tiny_budget_never_exceeds_the_limit() -> None:
    """The old 200-char floor returned ~64 tokens for a 10-token budget."""
    mw = ToolResultBudgetMiddleware(max_tokens=10)
    result = await _run(mw, content="x" * 100_000)

    assert isinstance(result.content, str)
    assert estimate_tokens(result.content) <= 10


@pytest.mark.parametrize("max_tokens", [1, 2, 5, 10, 20, 50])
@pytest.mark.parametrize("chunk", ["x", "项目助手"])
def test_truncate_head_tail_never_exceeds_tiny_budgets(max_tokens: int, chunk: str) -> None:
    text = chunk * 100_000
    out = _truncate_head_tail(
        text,
        max_tokens=max_tokens,
        original_tokens=estimate_tokens(text),
        spill_path=None,
    )
    assert estimate_tokens(out) <= max_tokens


def test_truncate_head_tail_never_truncates_a_spill_path() -> None:
    """A budget too small for the full marker must drop the path, not cut it."""
    text = "x" * 100_000
    path = ".tool-outputs/tthread-x-web_fetch-call-1-0123456789ab.txt"
    for max_tokens in (1, 2, 5, 10, 20):
        out = _truncate_head_tail(
            text,
            max_tokens=max_tokens,
            original_tokens=estimate_tokens(text),
            spill_path=path,
        )
        assert estimate_tokens(out) <= max_tokens
        if ".tool-outputs" in out:
            assert path in out, "marker exposed a partial spill path"


@pytest.mark.asyncio
@pytest.mark.parametrize("max_tokens", [1, 2, 5, 10, 20, 30])
async def test_tiny_budget_markers_only_name_existing_spills(
    workspace: BackendWorkspace, tmp_path: Path, max_tokens: int
) -> None:
    mw = ToolResultBudgetMiddleware(max_tokens=max_tokens, spill_dir=".tool-outputs", workspace=workspace)
    body = "y" * 100_000
    result = await _run(mw, content=body, tool="web_fetch", call_id=f"call-{max_tokens}")

    assert isinstance(result.content, str)
    assert estimate_tokens(result.content) <= max_tokens
    _assert_referenced_spills_exist(result.content, tmp_path)
    spilled = sorted((tmp_path / ".tool-outputs").glob("*.txt"))
    assert len(spilled) == 1
    assert spilled[0].read_text(encoding="utf-8") == body


@pytest.mark.asyncio
async def test_awrap_tool_call_spills_via_awrite_text_without_blocking_event_loop() -> None:
    written: dict[str, str] = {}

    class _AsyncOnlyWorkspace:
        def write_text(self, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("desktop relay backend cannot block the event loop; use the async API")

        async def awrite_text(self, path: str, content: str, *, force: bool = True) -> None:
            assert force is True
            written[path] = content

    mw = ToolResultBudgetMiddleware(
        max_tokens=100,
        spill_dir=".tool-outputs",
        workspace=_AsyncOnlyWorkspace(),
    )
    body = "line\n" * 10_000
    result = await _run(mw, content=body, tool="localfs_read", call_id="call-async")

    assert isinstance(result.content, str)
    assert len(written) == 1
    ((path, content),) = written.items()
    assert path.startswith(".tool-outputs/") and path.endswith(".txt")
    assert content == body
    assert path in result.content


@pytest.mark.parametrize(
    "bad_dir",
    [
        "~/evil-spill",
        "~",
        "/tmp/evil-spill",
        "../outside",
        "sub/../outside",
        ".",
        "C:\\evil",
    ],
)
def test_spill_dir_validation_rejects_unsafe_paths(tmp_path: Path, bad_dir: str) -> None:
    from octop_harness.config import HarnessAgentConfig

    with pytest.raises(ValueError, match="tool_result_spill_dir"):
        ToolResultBudgetMiddleware(max_tokens=100, spill_dir=bad_dir)

    with pytest.raises(ValueError, match="tool_result_spill_dir"):
        HarnessAgentConfig(workspace_dir=tmp_path, tool_result_spill_dir=bad_dir)


def test_spill_dir_validation_accepts_empty_and_workspace_relative_subpaths(tmp_path: Path) -> None:
    from octop_harness.config import HarnessAgentConfig

    assert ToolResultBudgetMiddleware(max_tokens=100, spill_dir="")._spill_dir == ""
    assert ToolResultBudgetMiddleware(max_tokens=100, spill_dir=".tool-outputs/sub/")._spill_dir == ".tool-outputs/sub"
    cfg = HarnessAgentConfig(workspace_dir=tmp_path, tool_result_spill_dir="cache/tool-outputs/")
    assert cfg.tool_result_spill_dir == "cache/tool-outputs"
