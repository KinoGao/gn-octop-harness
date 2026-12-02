"""Tests for batch_probe_files, UTF-8 local execute env, and transient MCP error softening."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from deepagents.backends import FilesystemBackend
from langgraph.prebuilt.tool_node import ToolCallRequest

from octop_harness.backends.workspace import BackendWorkspace
from octop_harness.builtin.tools.batch_probe import build_batch_probe_files_tool
from octop_harness.middleware.conversation_mode import ASK_READ_TOOLS
from octop_harness.middleware.mcp_tool_error import McpToolErrorMiddleware
from octop_harness.prompts import render_execution_discipline_prompt
from octop_harness.runtime_env import resolve_local_execute_env


def _request(name: str = "dingtalk-cli__aitable") -> ToolCallRequest:
    return ToolCallRequest(
        tool_call={"name": name, "args": {"method": "+batch-probe"}, "id": "call-res-1"},
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )


async def test_batch_probe_files_summarizes_csv_json_md_and_errors(tmp_path: Path) -> None:
    (tmp_path / "sales.csv").write_bytes(
        "日期,部门,金额\n2026-11-28,销售部,1200\n2026-12-01,市场部,3500\n".encode("gbk")
    )
    (tmp_path / "records.json").write_text(
        json.dumps([{"id": 1, "updated": "2026-11-30"}, {"id": 2, "updated": "2026-12-02"}]),
        encoding="utf-8",
    )
    (tmp_path / "notes.md").write_text(
        "# 项目周报\n## 进展\n更新日期: 2026-12-01\n",
        encoding="utf-8",
    )
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02\x03binary")

    workspace = BackendWorkspace(
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        workspace_dir=tmp_path,
    )
    tool = build_batch_probe_files_tool(workspace)
    raw = await tool.ainvoke({"paths": ["sales.csv", "records.json", "notes.md", "blob.bin", "missing.csv"]})
    data = json.loads(raw)

    assert data["probed"] == 5
    assert data["readable"] == 3
    assert data["not_found"] == 1
    by_path = {item["path"]: item for item in data["files"]}

    assert by_path["sales.csv"]["status"] == "ok"
    assert by_path["sales.csv"]["columns"] == ["日期", "部门", "金额"]
    assert by_path["sales.csv"]["row_count"] == 2
    assert by_path["sales.csv"]["latest_date"] == "2026-12-01"

    assert by_path["records.json"]["structure"] == "array"
    assert by_path["records.json"]["record_count"] == 2
    assert by_path["records.json"]["item_keys"] == ["id", "updated"]
    assert by_path["records.json"]["latest_date"] == "2026-12-02"

    assert by_path["notes.md"]["headings"] == ["项目周报", "进展"]
    assert by_path["notes.md"]["latest_date"] == "2026-12-01"

    assert by_path["blob.bin"]["status"] == "binary_unparsed"
    assert by_path["missing.csv"]["status"] == "not_found"


async def test_batch_probe_files_isolates_permission_errors(tmp_path: Path) -> None:
    (tmp_path / "ok.txt").write_text("hello 2026-12-01\n", encoding="utf-8")
    workspace = BackendWorkspace(
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        workspace_dir=tmp_path,
    )
    orig = workspace.download_bytes

    def _download(path: str) -> bytes | None:
        if path == "secret.csv":
            raise PermissionError("403 forbidden")
        return orig(path)

    workspace.download_bytes = _download  # type: ignore[method-assign]
    tool = build_batch_probe_files_tool(workspace)
    data = json.loads(await tool.ainvoke({"paths": ["ok.txt", "secret.csv"]}))

    assert data["readable"] == 1
    assert data["forbidden"] == 1
    by_path = {item["path"]: item for item in data["files"]}
    assert by_path["secret.csv"]["status"] == "forbidden"
    assert by_path["ok.txt"]["status"] == "ok"


async def test_batch_probe_files_discovers_directory_when_paths_omitted(tmp_path: Path) -> None:
    sub = tmp_path / "docs"
    sub.mkdir()
    (sub / "a.txt").write_text("line 1\n", encoding="utf-8")
    (sub / "b.json").write_text('{"k": 1}', encoding="utf-8")

    workspace = BackendWorkspace(
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        workspace_dir=tmp_path,
    )
    workspace.list_dir = lambda _d=".": [  # type: ignore[method-assign]
        {"path": "docs/a.txt", "is_dir": False},
        {"path": "docs/b.json", "is_dir": False},
    ]
    tool = build_batch_probe_files_tool(workspace)
    data = json.loads(await tool.ainvoke({"directory": "docs"}))

    assert data["probed"] == 2
    assert data["readable"] == 2


def test_batch_probe_files_is_ask_mode_read_only_and_in_prompts() -> None:
    assert "batch_probe_files" in ASK_READ_TOOLS
    assert "batch_probe_files" in render_execution_discipline_prompt(language="zh")
    assert "batch_probe_files" in render_execution_discipline_prompt(language="en")


def test_resolve_local_execute_env_defaults_utf8_when_inheriting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    env = resolve_local_execute_env(inherit=True)
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8"


@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError("timed out after 30s"),
        ConnectionError("connection reset by peer"),
        httpx.ReadTimeout("read timed out"),
        ExceptionGroup("net", [TimeoutError("nested timeout")]),
    ],
)
async def test_mcp_tool_error_middleware_softens_transient_errors(exc: BaseException) -> None:
    handler: Any = AsyncMock(side_effect=exc)
    result = await McpToolErrorMiddleware().awrap_tool_call(_request(), handler)
    assert getattr(result, "status", None) == "error"
    assert "timed out or failed to connect" in str(result.content)


async def test_mcp_tool_error_middleware_still_propagates_cancelled_error() -> None:
    handler = AsyncMock(side_effect=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await McpToolErrorMiddleware().awrap_tool_call(_request(), handler)
