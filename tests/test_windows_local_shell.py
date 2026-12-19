"""Host shell selection and the execute tool advertised to Windows agents."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain.agents.middleware import ModelRequest, ModelResponse
from langgraph.prebuilt.tool_node import ToolCallRequest

from octop_harness.backends.local_shell import HarnessLocalShellBackend, rewrite_virtual_paths_in_command
from octop_harness.middleware.filesystem_guard import FilesystemGuardMiddleware


def test_execute_advertises_the_selected_shell_and_uses_literal_cwd(tmp_path: Path) -> None:
    backend = HarnessLocalShellBackend(root_dir=tmp_path, workspace_dir=tmp_path, inherit_env=False)
    backend._powershell = "powershell.exe"
    workspace = SimpleNamespace(backend=SimpleNamespace(default=backend))
    guard = FilesystemGuardMiddleware(workspace=workspace, workspace_dir=tmp_path)
    tools = FilesystemMiddleware(backend=backend).tools
    request = ModelRequest(model=object(), messages=[], tools=tools)

    def check_tools(item: ModelRequest) -> ModelResponse:
        execute = next(tool for tool in item.tools if tool.name == "execute")
        assert "Windows PowerShell" in execute.description
        assert "Get-ChildItem" in execute.description
        assert sys.executable in execute.description
        assert "Chain commands" not in execute.description
        assert "workspace-relative" in execute.args_schema.model_json_schema()["properties"]["cwd"]["description"]
        return ModelResponse(result=[])

    guard.wrap_model_call(request, check_tools)
    call = ToolCallRequest(
        tool_call={"name": "execute", "args": {"cwd": "项目 [A]'s", "command": "Get-Location"}, "id": "1"},
        tool=None,
        state={},
        runtime=None,
    )
    resolved = guard._resolve_relative_paths(call)
    assert isinstance(resolved, ToolCallRequest)
    command = resolved.tool_call["args"]["command"]
    assert "Set-Location -LiteralPath '" in command
    assert "项目 [A]''s'" in command
    with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, b"", b"")) as run:
        backend.execute(command)
    assert run.call_args.args[0][0] == "powershell.exe"
    assert run.call_args.kwargs["shell"] is False
    env = run.call_args.kwargs["env"]
    assert env["PYTHONUTF8"] == "1"
    assert env["OCTOP_SCRIPT_TEMP_DIR"]


def test_powershell_virtual_cwd_uses_storage_root(tmp_path: Path) -> None:
    backend = HarnessLocalShellBackend(root_dir=tmp_path, workspace_dir=tmp_path / "work")
    backend._powershell = "powershell.exe"
    for cwd, expected in [("/", tmp_path), ("/月度 报表", tmp_path / "月度 报表")]:
        literal = str(expected).replace("'", "''")
        assert backend.command_with_cwd("Get-Location", cwd).startswith(f"Set-Location -LiteralPath '{literal}' ")
    native = r"D:\Reports"
    assert native in backend.command_with_cwd("Get-Location", native)


@pytest.mark.skipif(os.name != "nt", reason="requires Windows PowerShell")
def test_powershell_unicode_and_native_exit_code(tmp_path: Path) -> None:
    backend = HarnessLocalShellBackend(root_dir=tmp_path, workspace_dir=tmp_path)
    command = 'cmd.exe /d /c "type C:/other/file.txt"'
    assert rewrite_virtual_paths_in_command(command, tmp_path, workspace_dir=tmp_path) == command
    assert backend.execute("Write-Output '中文'").output.strip() == "中文"
    assert backend.execute("Get-Item -LiteralPath './missing'").exit_code != 0
    assert backend.execute('cmd.exe /d /c "exit 7"').exit_code == 7
