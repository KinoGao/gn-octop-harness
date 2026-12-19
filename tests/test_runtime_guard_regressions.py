"""Regression coverage for composed filesystem guards and task evidence."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from deepagents.backends import FilesystemBackend
from deepagents.middleware.filesystem import FilesystemMiddleware, FilesystemPermission
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from octop_harness.agent import HarnessAgent
from octop_harness.backends.workspace import BackendWorkspace
from octop_harness.builtin.tools.batch_probe import build_batch_probe_files_tool
from octop_harness.config import HarnessAgentConfig, ModelConfig, ProviderConfig
from octop_harness.middleware.filesystem_guard import FilesystemGuardMiddleware
from octop_harness.middleware.hashline_edit import line_hash
from octop_harness.middleware.mcp_tool_error import McpToolErrorMiddleware
from octop_harness.middleware.skill_filter import SkillFilterMiddleware
from octop_harness.middleware.task_reliability import TaskReliabilityMiddleware
from octop_harness.middleware.tool_guard import ToolGuardMiddleware
from octop_harness.security.tool_guard import ToolGuardEngine


class ScenarioModel(FakeMessagesListChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> ScenarioModel:
        return self


@pytest.fixture
def harness_factory(tmp_path: Path) -> Iterator[Callable[..., HarnessAgent]]:
    agents: list[HarnessAgent] = []

    def build(**kwargs: Any) -> HarnessAgent:
        agent = HarnessAgent(
            HarnessAgentConfig(
                workspace_dir=tmp_path,
                backend={"type": "filesystem", "root_dir": str(tmp_path), "virtual_mode": True},
                providers=[
                    ProviderConfig(
                        id="test",
                        base_url="https://example.invalid/v1",
                        api_key="sk-test",
                        models=[ModelConfig(id="test-model")],
                    )
                ],
                memory_enabled=False,
                checkpointer=False,
                **kwargs,
            )
        )
        agents.append(agent)
        return agent

    yield build
    for agent in agents:
        agent.close()


def _call(name: str, call_id: str, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "id": call_id, "args": args}])


def _graph(responses: list[AIMessage], tools: list[Any], middleware: list[Any], saver: Any = None) -> Any:
    return create_agent(
        ScenarioModel(responses=responses),
        tools=tools,
        middleware=middleware,
        checkpointer=saver or InMemorySaver(),
    )


def _batch_tool(agent: HarnessAgent) -> Any:
    return next(tool for tool in agent._build_tools() if tool.name == "batch_probe_files")


@pytest.mark.parametrize("discovery", [False, True])
@pytest.mark.parametrize("policy_path", ["virtual", "host"])
async def test_batch_enforces_configured_read_denies_before_download(
    tmp_path: Path, harness_factory: Callable[..., HarnessAgent], discovery: bool, policy_path: str
) -> None:
    (tmp_path / "secret.txt").write_text("secret content", encoding="utf-8")
    (tmp_path / "public.txt").write_text("public content", encoding="utf-8")
    agent = harness_factory(
        permissions=[
            FilesystemPermission(
                paths=["/secret.txt" if policy_path == "virtual" else str(tmp_path / "secret.txt")],
                operations=["read"],
                mode="deny",
            )
        ]
    )
    download = MagicMock(wraps=agent.workspace.download_bytes)
    agent.workspace.download_bytes = download
    args = {"directory": "."} if discovery else {"paths": ["secret.txt", "public.txt"]}
    result = json.loads(await _batch_tool(agent).ainvoke(args))

    assert result["forbidden"] == 1
    assert result["readable"] == 1
    assert "secret content" not in json.dumps(result)
    assert all("secret" not in attempt.args[0] for attempt in download.call_args_list)


@pytest.mark.parametrize("location", ["mount", "workspace"])
@pytest.mark.parametrize("denied", [False, True])
async def test_batch_checks_both_read_fallback_locations(tmp_path: Path, location: str, denied: bool) -> None:
    mount = tmp_path / "mount"
    workspace_dir = mount / "workspace"
    workspace_dir.mkdir(parents=True)
    target = (mount if location == "mount" else workspace_dir) / "secret.txt"
    target.write_text("protected content", encoding="utf-8")
    workspace = BackendWorkspace(FilesystemBackend(root_dir=mount, virtual_mode=True), workspace_dir)
    permissions = [FilesystemPermission(paths=[target.as_posix()], operations=["read"], mode="deny")] if denied else []
    download = MagicMock(wraps=workspace.download_bytes)
    workspace.download_bytes = download
    batch = build_batch_probe_files_tool(workspace, permissions=permissions)

    result = json.loads(await batch.ainvoke({"paths": ["secret.txt"]}))

    assert result["forbidden"] == int(denied)
    assert result["readable"] == int(not denied)
    assert download.call_count == int(not denied)


@pytest.mark.parametrize("location", ["skills", ".octop/skills"])
@pytest.mark.parametrize("requested", ["skills", ".octop/skills"])
async def test_batch_checks_prefixed_and_legacy_skill_read_candidates(
    tmp_path: Path, location: str, requested: str
) -> None:
    target = tmp_path / location / "private-skill" / "SKILL.md"
    target.parent.mkdir(parents=True)
    target.write_text("protected instructions", encoding="utf-8")
    workspace = BackendWorkspace(
        FilesystemBackend(root_dir=tmp_path, virtual_mode=True), tmp_path, system_files_path=".octop"
    )
    download = MagicMock(wraps=workspace.download_bytes)
    workspace.download_bytes = download
    batch = build_batch_probe_files_tool(
        workspace, permissions=[FilesystemPermission(paths=[target.as_posix()], operations=["read"], mode="deny")]
    )

    result = json.loads(await batch.ainvoke({"paths": [f"{requested}/private-skill/SKILL.md"]}))

    assert result["forbidden"] == 1
    download.assert_not_called()


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlink behavior")
@pytest.mark.parametrize("disabled", [False, True])
async def test_batch_checks_symlink_targets(
    tmp_path: Path, harness_factory: Callable[..., HarnessAgent], disabled: bool
) -> None:
    target = tmp_path / "skills" / "private-skill" / "SKILL.md"
    target.parent.mkdir(parents=True)
    target.write_text("protected instructions", encoding="utf-8")
    (tmp_path / "alias.md").symlink_to(target)
    agent = harness_factory(
        skills_disabled=frozenset({"private-skill"}) if disabled else frozenset(),
        permissions=[]
        if disabled
        else [FilesystemPermission(paths=[target.as_posix()], operations=["read"], mode="deny")],
    )
    download = MagicMock(wraps=agent.workspace.download_bytes)
    agent.workspace.download_bytes = download

    result = json.loads(await _batch_tool(agent).ainvoke({"paths": ["alias.md"]}))

    assert result["forbidden"] == 1
    download.assert_not_called()


async def test_batch_preserves_first_match_allow_exceptions(
    tmp_path: Path, harness_factory: Callable[..., HarnessAgent]
) -> None:
    (tmp_path / "public.txt").write_text("public", encoding="utf-8")
    agent = harness_factory(
        permissions=[
            FilesystemPermission(paths=["/public.txt"], operations=["read"], mode="allow"),
            FilesystemPermission(paths=["/**"], operations=["read"], mode="deny"),
        ]
    )

    result = json.loads(await _batch_tool(agent).ainvoke({"paths": ["public.txt"]}))

    assert result["readable"] == 1
    assert result["forbidden"] == 0


async def test_batch_denied_directory_is_not_listed(
    tmp_path: Path, harness_factory: Callable[..., HarnessAgent]
) -> None:
    agent = harness_factory(permissions=[FilesystemPermission(paths=["/private/**"], operations=["read"], mode="deny")])
    listing = MagicMock(return_value=[])
    agent.workspace.list_dir = listing
    result = json.loads(await _batch_tool(agent).ainvoke({"directory": "private"}))
    listing.assert_not_called()
    assert result["forbidden"] == 1


@pytest.mark.parametrize("discovery", [False, True])
async def test_batch_cannot_read_disabled_skills(
    tmp_path: Path, harness_factory: Callable[..., HarnessAgent], discovery: bool
) -> None:
    skill = tmp_path / "skills" / "private-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("disabled instructions", encoding="utf-8")
    agent = harness_factory(skills_disabled=frozenset({"private-skill"}))
    args = {"directory": "skills/private-skill"} if discovery else {"paths": ["skills/private-skill/SKILL.md"]}
    result = json.loads(await _batch_tool(agent).ainvoke(args))
    assert result["forbidden"] == 1
    assert "disabled instructions" not in json.dumps(result)


@pytest.mark.parametrize("approved", [False, True])
async def test_batch_interrupt_requires_approval_before_reading(
    tmp_path: Path, harness_factory: Callable[..., HarnessAgent], approved: bool
) -> None:
    (tmp_path / "secret.txt").write_text("approved secret", encoding="utf-8")
    agent = harness_factory(
        permissions=[FilesystemPermission(paths=["/secret.txt"], operations=["read"], mode="interrupt")]
    )
    download = MagicMock(wraps=agent.workspace.download_bytes)
    agent.workspace.download_bytes = download
    graph = _graph(
        [_call("batch_probe_files", "probe", paths=["secret.txt"]), AIMessage(content="inspected")],
        [_batch_tool(agent)],
        [TaskReliabilityMiddleware()],
    )
    config = {"configurable": {"thread_id": "batch-approval"}}
    state = await graph.ainvoke({"messages": [HumanMessage(content="inspect")]}, config)
    assert state.get("__interrupt__")
    download.assert_not_called()
    state = await graph.ainvoke(Command(resume={"decisions": [{"type": "approve" if approved else "reject"}]}), config)
    message = next(message for message in state["messages"] if isinstance(message, ToolMessage))
    result = json.loads(message.text)
    assert result["readable"] == int(approved)
    assert download.call_count == int(approved)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_windows_system_write_after_comment_is_hard_blocked(newline: str) -> None:
    engine = ToolGuardEngine(enabled=True, mode="require_approval")
    result = engine.guard(
        "execute", {"command": "# prepare output" + newline + r'Set-Content "C:\Windows\System32\marker.txt" "x"'}
    )
    assert result is not None
    assert engine.should_hard_block(result)


@pytest.mark.parametrize(
    "command",
    [
        "Remove-Item report.xlsx",
        "sudo whoami",
        "powershell -EncodedCommand SQBFAFgAIAAoACkA",
    ],
)
def test_comment_prefix_does_not_suppress_shell_rules(command: str) -> None:
    engine = ToolGuardEngine(enabled=True, mode="require_approval")
    baseline = engine.guard("execute", {"command": command})
    result = engine.guard("execute", {"command": "# prepare output\n" + command})
    assert baseline is not None and engine.should_block(baseline)
    assert result is not None and engine.should_block(result)
    assert {finding.rule_id for finding in baseline.findings} <= {finding.rule_id for finding in result.findings}


def test_comment_only_commands_are_harmless() -> None:
    engine = ToolGuardEngine(enabled=True, mode="require_approval")
    result = engine.guard("execute", {"command": '# Remove-Item "C:\\Windows\\marker.txt"\n# sudo whoami\n'})
    assert result is not None
    assert not engine.should_block(result)


@pytest.mark.parametrize(
    "name,args",
    [
        ("write_file", {"file_path": "marker.txt", "base_dir": "C:/Windows/System32", "content": "x"}),
        ("execute", {"command": "Set-Content marker.txt x", "cwd": "C:/Windows/System32"}),
    ],
)
async def test_production_guards_check_resolved_paths(
    harness_factory: Callable[..., HarnessAgent], name: str, args: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = harness_factory(tool_guard_enabled=True)
    monkeypatch.setattr("octop_harness.middleware.tool_guard.interrupt", lambda _: pytest.fail("must hard block"))
    final = AsyncMock(return_value=ToolMessage(content="executed", tool_call_id="protected"))
    handler = final
    for middleware in reversed(agent._build_middleware()):
        if isinstance(middleware, (FilesystemGuardMiddleware, ToolGuardMiddleware, SkillFilterMiddleware)):
            handler = partial(middleware.awrap_tool_call, handler=handler)
    request = ToolCallRequest(
        tool_call={"name": name, "args": args, "id": "protected"}, tool=None, state={}, runtime=None
    )
    result = await handler(request)
    final.assert_not_awaited()
    assert isinstance(result, ToolMessage)
    assert result.status == "error"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("case", ["valid", "missing", "ambiguous", "extra_path", "deny_read", "deny_write"])
async def test_batch_edit_runs_once_after_all_matches_and_permissions(
    tmp_path: Path, harness_factory: Callable[..., HarnessAgent], asynchronous: bool, case: str
) -> None:
    target = tmp_path / "notes.txt"
    original = "first\nsecond\nitem item\n"
    target.write_text(original, encoding="utf-8")
    permissions = []
    if case.startswith("deny_"):
        permissions = [FilesystemPermission(paths=["/notes.txt"], operations=[case[5:]], mode="deny")]
    agent = harness_factory(permissions=permissions)
    edits: list[dict[str, Any]] = [
        {"old_string": "changed\nsecond", "new_string": "combined"},
        {"old_string": "item", "new_string": "done", "replace_all": True},
    ]
    if case == "missing":
        edits[1]["old_string"] = "missing"
    if case == "ambiguous":
        edits[1]["replace_all"] = False
    if case == "extra_path":
        edits[1]["file_path"] = "/other.txt"
    middleware = agent._build_middleware()
    guard = next(item for item in middleware if isinstance(item, FilesystemGuardMiddleware))
    filesystem = FilesystemMiddleware(backend=agent.backend, tools=["read_file", "edit_file"], permissions=permissions)
    download = MagicMock(wraps=agent.backend.download_files)
    agent.backend.download_files = download
    write = MagicMock(wraps=agent.backend.edit)
    agent.backend.edit = write
    graph = _graph(
        [
            _call(
                "edit_file",
                "edit",
                file_path="/notes.txt",
                old_string="first",
                new_string="changed",
                additional_edits=edits,
            ),
            AIMessage(content="finished"),
        ],
        [],
        [guard, *agent._build_reliability_middleware(), filesystem],
    )
    inputs = {"messages": [HumanMessage(content="edit")]}
    config = {"configurable": {"thread_id": "batch-edit"}}
    state = await graph.ainvoke(inputs, config) if asynchronous else graph.invoke(inputs, config)
    results = [message for message in state["messages"] if isinstance(message, ToolMessage)]
    assert len(results) == 1 and results[0].tool_call_id == "edit"
    if case == "valid":
        assert results[0].status == "success"
        assert target.read_text(encoding="utf-8") == "combined\ndone done\n"
        write.assert_called_once()
        assert "edit" in state["tool_observations"]
    else:
        assert results[0].status == "error"
        assert target.read_text(encoding="utf-8") == original
        write.assert_not_called()
        if case in ("missing", "ambiguous"):
            assert "3" in results[0].content
        else:
            download.assert_not_called()


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_hashline_mutation_invalidates_earlier_evidence(
    tmp_path: Path, harness_factory: Callable[..., HarnessAgent], asynchronous: bool
) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("before\n", encoding="utf-8")
    agent = harness_factory(hashline_edit_enabled=True)
    tools = [
        StructuredTool.from_function(lambda file_path: "1  before\n", name="read_file", description="Read file"),
        StructuredTool.from_function(
            lambda file_path, old_string="", new_string="", start_anchor="": "unexpected edit",
            name="edit_file",
            description="Edit file",
        ),
    ]
    graph = _graph(
        [
            _call("read_file", "old-read", file_path="/notes.txt"),
            _call(
                "edit_file", "edit", file_path="/notes.txt", start_anchor=f"1#{line_hash('before')}", new_string="after"
            ),
            _call("task_checkpoint", "stale", goal="Edit notes", status="completed", evidence=["old-read"]),
            AIMessage(content="edited"),
        ],
        tools,
        agent._build_reliability_middleware(),
    )
    inputs = {"messages": [HumanMessage(content="edit")]}
    config = {"configurable": {"thread_id": "hashline"}}
    state = await graph.ainvoke(inputs, config) if asynchronous else graph.invoke(inputs, config)
    assert target.read_text(encoding="utf-8") == "after\n"
    assert "edit" in state["tool_observations"]
    assert state["tool_observations"]["edit"]["verification"] is False
    stale = next(
        message for message in state["messages"] if isinstance(message, ToolMessage) and message.tool_call_id == "stale"
    )
    assert stale.status == "error"


@pytest.mark.parametrize(
    "status,outcome", [(401, "authorization_required"), (403, "permission_required"), (429, "rate_limited")]
)
@pytest.mark.parametrize("grouped", [False, True])
def test_mcp_http_failures_recover_on_next_user_turn(status: int, outcome: str, grouped: bool) -> None:
    attempts: list[int] = []

    def remote_write() -> str:
        attempts.append(1)
        if len(attempts) == 1:
            error = httpx.HTTPStatusError(
                "request rejected",
                request=httpx.Request("POST", "https://example.invalid/write"),
                response=httpx.Response(status),
            )
            if grouped:
                raise ExceptionGroup("MCP failed", [ExceptionGroup("HTTP failed", [error])])
            raise error
        return "saved"

    tools = [StructuredTool.from_function(remote_write, description="Write remotely")]
    saver = InMemorySaver()
    config = {"configurable": {"thread_id": "recovery"}}
    middleware = [TaskReliabilityMiddleware(), McpToolErrorMiddleware()]
    first = _graph([_call("remote_write", "first"), AIMessage(content="wait")], tools, middleware, saver)
    state = first.invoke({"messages": [HumanMessage(content="write")]}, config)
    assert state["tool_observations"]["first"]["outcome"] == outcome
    resumed = _graph([_call("remote_write", "retry"), AIMessage(content="saved")], tools, middleware, saver)
    state = resumed.invoke(
        {"messages": [HumanMessage(content="permission granted and backoff elapsed, continue")]}, config
    )
    assert len(attempts) == 2
    assert state["tool_observations"]["retry"]["outcome"] == "success"


@pytest.mark.parametrize("truncated", [False, True])
@pytest.mark.parametrize(
    "paths", [["ok.txt"], ["missing.txt"], ["ok.txt", "missing.txt"], ["blob.bin"], ["bad.json"], []]
)
async def test_batch_verification_requires_successful_nonempty_probe(
    tmp_path: Path,
    harness_factory: Callable[..., HarnessAgent],
    paths: list[str],
    truncated: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if paths:
        (tmp_path / "ok.txt").write_text("verified", encoding="utf-8")
        (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02")
        (tmp_path / "bad.json").write_text("{invalid json}", encoding="utf-8")
    if truncated:
        monkeypatch.setattr("octop_harness.builtin.tools.batch_probe._MAX_RESULT_CHARS", 80)
    agent = harness_factory()
    batch = _batch_tool(agent)
    graph = _graph(
        [
            _call("batch_probe_files", "probe", paths=paths),
            _call("task_checkpoint", "done", goal="Inspect files", status="completed", evidence=["probe"]),
            AIMessage(content="checked"),
        ],
        [batch],
        [TaskReliabilityMiddleware()],
    )
    state = await graph.ainvoke(
        {"messages": [HumanMessage(content="inspect")]}, {"configurable": {"thread_id": "batch"}}
    )
    assert (batch.metadata or {}).get("read_only") is True
    observed = state["tool_observations"]["probe"]
    assert observed["verification"] is True
    success = paths == ["ok.txt"]
    assert observed["outcome"] == ("success" if success else "error")
    probe = next(
        message for message in state["messages"] if isinstance(message, ToolMessage) and message.tool_call_id == "probe"
    )
    assert probe.artifact["outcome"] == ("success" if success else "error")
    if truncated:
        assert "summary truncated" in probe.text
    done = next(
        message for message in state["messages"] if isinstance(message, ToolMessage) and message.tool_call_id == "done"
    )
    assert done.status == ("success" if success else "error")
