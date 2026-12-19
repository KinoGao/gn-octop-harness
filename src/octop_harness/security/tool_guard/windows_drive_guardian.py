"""Context-aware Windows sensitive C: drive and system directory guardian.

Enforces two complementary policies for desktop office workloads:

1. **Hard block** writes/deletes/modifications targeting Windows system
   directories (``C:\\Windows``, ``C:\\Program Files``, ``C:\\ProgramData``,
   ``C:\\Boot``, ``C:\\Recovery``, ``$env:SystemRoot``, etc.) — rejected
   immediately even under ``require_approval`` mode.
2. **Approval gate** for any shell command referencing sensitive drive ``C:``
   paths outside the explicitly allowed workspace roots and the isolated
   Windows temporary script directory (``%TEMP%\\octop-scripts``). Each path
   token is inspected independently so mixing a temp script path with an
   unauthorized ``C:`` path can never bypass the check.
"""

from __future__ import annotations

import posixpath
import re
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from octop_harness.runtime_env import resolve_script_temp_dir
from octop_harness.security.tool_guard.models import (
    GuardFinding,
    GuardSeverity,
    GuardThreatCategory,
)

_SHELL_TOOLS = frozenset({"bash", "execute"})
_FILE_MUTATION_TOOLS = frozenset({"write_file", "edit_file", "delete", "delete_file"})

_WINDOWS_SYSTEM_PREFIXES: tuple[str, ...] = (
    "c:/windows",
    "c:/program files",
    "c:/program files (x86)",
    "c:/programdata",
    "c:/boot",
    "c:/recovery",
    "c:/system volume information",
)

_WINDOWS_TEMP_SCRIPT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^c:/users/[^/]+/appdata/local/temp/octop-scripts(?:/|$)"),
    re.compile(r"^c:/windows/temp/octop-scripts(?:/|$)"),
    re.compile(r"^c:/temp/octop-scripts(?:/|$)"),
)

# Quoted C: paths (allowing spaces) or bare C: path tokens.
_C_DRIVE_PATH_RE = re.compile(
    r"""(?P<q>["'])(?P<quoted>[cC]:[\\/][^"'\r\n]*)(?P=q)"""
    r"""|(?<![A-Za-z0-9_])(?P<bare>[cC]:(?:[\\/][^\s"'`;&|<>()]+|[\\/]))""",
)

_WINDOWS_SYSTEM_ENV_RE = re.compile(
    r"(?:\$env:(?:SystemRoot|WINDIR|ProgramFiles|ProgramData)\b"
    r"|%(?:SystemRoot|WINDIR|ProgramFiles(?:\(x86\))?|ProgramData)%)",
    re.IGNORECASE,
)

_WINDOWS_DRIVE_ENV_RE = re.compile(
    r"(?:\$env:SystemDrive\b|%SystemDrive%)",
    re.IGNORECASE,
)

_WRITE_OR_DELETE_INTENT_RE = re.compile(
    r"(?:"
    r"(?<!2)>{1,2}\s*(?!&1\b)"
    r"|\b(?:Set-Content|Add-Content|Out-File|New-Item|Copy-Item|Move-Item|Rename-Item|Remove-Item|Clear-Content)\b"
    r"|\b(?:del|erase|rd|rmdir|rm|mv|cp|copy|xcopy|robocopy|mkdir|md|touch|tee|icacls|takeown|attrib)\b"
    r"|\breg\s+(?:add|delete|import)\b"
    r"|\bsc\s+(?:create|delete|config)\b"
    r"|(?:^|[;&|\n]\s*)ri(?:\s|$)"
    r"|\b(?:shutil\.(?:rmtree|move|copy)|os\.(?:remove|unlink|rmdir))\s*\("
    r"|\.unlink\s*\("
    r"|\.write_(?:text|bytes)\s*\("
    r"|\bopen\([^)]*['\"][wax]"
    r"|\[(?:System\.)?IO\.(?:File|Directory)\]::(?:Delete|Write|Move|Create|Copy)\b"
    r")",
    re.IGNORECASE,
)


def normalize_windows_c_path(raw: str) -> str | None:
    """Normalize a ``C:`` drive path to lowercase POSIX form with ``..`` resolved."""
    text = raw.strip().replace("\\", "/")
    if len(text) < 2 or text[0].lower() != "c" or text[1] != ":":
        return None
    tail = text[2:]
    if not tail:
        return "c:/"
    if not tail.startswith("/"):
        tail = "/" + tail
    normalized_tail = posixpath.normpath(tail)
    if not normalized_tail.startswith("/"):
        normalized_tail = "/" + normalized_tail
    return f"c:{normalized_tail.lower()}"


def _is_under_root(norm_path: str, norm_root: str) -> bool:
    if not norm_root or norm_root == "c:/":
        return False
    root = norm_root.rstrip("/")
    return norm_path == root or norm_path.startswith(root + "/")


def _is_temp_script_path(norm_path: str, extra_temp_roots: tuple[str, ...]) -> bool:
    if any(pat.match(norm_path) for pat in _WINDOWS_TEMP_SCRIPT_PATTERNS):
        return True
    return any(_is_under_root(norm_path, root) for root in extra_temp_roots)


def _is_windows_system_path(norm_path: str, extra_temp_roots: tuple[str, ...]) -> bool:
    if _is_temp_script_path(norm_path, extra_temp_roots):
        return False
    return any(_is_under_root(norm_path, prefix) for prefix in _WINDOWS_SYSTEM_PREFIXES)


def _has_write_or_delete_intent(command: str) -> bool:
    return bool(_WRITE_OR_DELETE_INTENT_RE.search(command))


class WindowsCDriveGuardian:
    """Guardian enforcing sensitive C: drive approval and Windows system-dir hard blocks."""

    name = "windows_c_drive_guardian"

    def __init__(
        self,
        *,
        allowed_roots: Sequence[str | Path] | None = None,
        temp_script_roots: Sequence[str | Path] | None = None,
    ) -> None:
        roots: list[str] = []
        for root in allowed_roots or ():
            norm = normalize_windows_c_path(str(root))
            if norm and norm != "c:/":
                roots.append(norm.rstrip("/"))
        self._allowed_roots: tuple[str, ...] = tuple(dict.fromkeys(roots))

        temp_roots: list[str] = []
        candidates = list(temp_script_roots or ())
        candidates.append(resolve_script_temp_dir())
        for temp_root in candidates:
            norm = normalize_windows_c_path(str(temp_root))
            if norm and norm != "c:/":
                temp_roots.append(norm.rstrip("/"))
        self._temp_roots: tuple[str, ...] = tuple(dict.fromkeys(temp_roots))

    def _is_exempt_c_path(self, norm_path: str) -> bool:
        if _is_temp_script_path(norm_path, self._temp_roots):
            return True
        return any(_is_under_root(norm_path, root) for root in self._allowed_roots)

    def reload(self) -> None:
        return None

    def guard(self, tool_name: str, params: dict[str, Any]) -> list[GuardFinding]:
        if tool_name in _FILE_MUTATION_TOOLS:
            return self._guard_file_tool(tool_name, params)
        if tool_name in _SHELL_TOOLS:
            return self._guard_shell_command(tool_name, params)
        return []

    def _guard_file_tool(self, tool_name: str, params: dict[str, Any]) -> list[GuardFinding]:
        findings: list[GuardFinding] = []
        for param_name in ("path", "file_path"):
            raw = params.get(param_name)
            if not raw:
                continue
            norm = normalize_windows_c_path(str(raw))
            if norm and _is_windows_system_path(norm, self._temp_roots):
                findings.append(
                    GuardFinding(
                        id=str(uuid.uuid4()),
                        rule_id="TOOL_FILE_WINDOWS_SYSTEM_WRITE",
                        category=GuardThreatCategory.SENSITIVE_FILE_ACCESS,
                        severity=GuardSeverity.CRITICAL,
                        title="Write or delete in Windows system directory is forbidden",
                        description=(f"Tool '{tool_name}' attempted to modify protected Windows system path '{raw}'."),
                        tool_name=tool_name,
                        param_name=param_name,
                        snippet=str(raw)[:120],
                        remediation=(
                            "Never write to or delete files under C:\\Windows, C:\\Program Files, or C:\\ProgramData."
                        ),
                        guardian=self.name,
                        hard_block=True,
                    )
                )
        return findings

    def _guard_shell_command(self, tool_name: str, params: dict[str, Any]) -> list[GuardFinding]:
        raw_command = params.get("command")
        if not raw_command:
            return []
        command = str(raw_command)
        if all(not line.strip() or line.lstrip().startswith("#") for line in command.splitlines()):
            return []

        has_mutation = _has_write_or_delete_intent(command)
        findings: list[GuardFinding] = []
        seen_system: set[str] = set()
        seen_c_paths: set[str] = set()

        # 1. Explicit C:\ or C:/ path tokens.
        for match in _C_DRIVE_PATH_RE.finditer(command):
            raw_path = match.group("quoted") or match.group("bare") or ""
            norm = normalize_windows_c_path(raw_path)
            if not norm:
                continue

            if has_mutation and _is_windows_system_path(norm, self._temp_roots):
                if norm not in seen_system:
                    seen_system.add(norm)
                    findings.append(
                        GuardFinding(
                            id=str(uuid.uuid4()),
                            rule_id="TOOL_CMD_WINDOWS_SYSTEM_WRITE",
                            category=GuardThreatCategory.SENSITIVE_FILE_ACCESS,
                            severity=GuardSeverity.CRITICAL,
                            title="Writing or deleting in Windows system directory is blocked",
                            description=(
                                f"Command targets protected Windows system directory '{raw_path}' "
                                "with write/delete intent."
                            ),
                            tool_name=tool_name,
                            param_name="command",
                            snippet=raw_path[:120],
                            remediation=(
                                "Do not write to or delete files under C:\\Windows, "
                                "C:\\Program Files, or C:\\ProgramData."
                            ),
                            guardian=self.name,
                            hard_block=True,
                        )
                    )
                continue

            if not self._is_exempt_c_path(norm) and norm not in seen_c_paths:
                seen_c_paths.add(norm)
                findings.append(
                    GuardFinding(
                        id=str(uuid.uuid4()),
                        rule_id="TOOL_CMD_WINDOWS_C_DRIVE",
                        category=GuardThreatCategory.SENSITIVE_FILE_ACCESS,
                        severity=GuardSeverity.HIGH,
                        title=(
                            "Command accesses sensitive drive C: outside authorized workspace and temp script directory"
                        ),
                        description=(
                            f"Command references C: drive path '{raw_path}' outside the authorized "
                            "folder and %TEMP%\\octop-scripts."
                        ),
                        tool_name=tool_name,
                        param_name="command",
                        snippet=raw_path[:120],
                        remediation="Confirm with the user before accessing or modifying paths on drive C:.",
                        guardian=self.name,
                        hard_block=False,
                    )
                )

        # 2. Windows system directory environment variables ($env:SystemRoot, %ProgramFiles%, etc.).
        sys_env_match = _WINDOWS_SYSTEM_ENV_RE.search(command)
        if sys_env_match:
            token = sys_env_match.group(0)
            if has_mutation:
                findings.append(
                    GuardFinding(
                        id=str(uuid.uuid4()),
                        rule_id="TOOL_CMD_WINDOWS_SYSTEM_WRITE",
                        category=GuardThreatCategory.SENSITIVE_FILE_ACCESS,
                        severity=GuardSeverity.CRITICAL,
                        title="Writing or deleting via Windows system directory variable is blocked",
                        description=f"Command targets Windows system directory via '{token}' with write/delete intent.",
                        tool_name=tool_name,
                        param_name="command",
                        snippet=token,
                        remediation="Do not write to or delete files under Windows system directories.",
                        guardian=self.name,
                        hard_block=True,
                    )
                )
            elif token.lower() not in seen_c_paths:
                seen_c_paths.add(token.lower())
                findings.append(
                    GuardFinding(
                        id=str(uuid.uuid4()),
                        rule_id="TOOL_CMD_WINDOWS_C_DRIVE",
                        category=GuardThreatCategory.SENSITIVE_FILE_ACCESS,
                        severity=GuardSeverity.HIGH,
                        title="Command references Windows system path variable on sensitive drive C:",
                        description=f"Command references '{token}'.",
                        tool_name=tool_name,
                        param_name="command",
                        snippet=token,
                        remediation="Confirm with the user before accessing Windows system directories.",
                        guardian=self.name,
                        hard_block=False,
                    )
                )

        # 3. %SystemDrive% / $env:SystemDrive references.
        drive_env_match = _WINDOWS_DRIVE_ENV_RE.search(command)
        if drive_env_match:
            token = drive_env_match.group(0)
            if token.lower() not in seen_c_paths:
                seen_c_paths.add(token.lower())
                findings.append(
                    GuardFinding(
                        id=str(uuid.uuid4()),
                        rule_id="TOOL_CMD_WINDOWS_C_DRIVE",
                        category=GuardThreatCategory.SENSITIVE_FILE_ACCESS,
                        severity=GuardSeverity.HIGH,
                        title="Command references Windows system drive variable",
                        description=f"Command references '{token}'.",
                        tool_name=tool_name,
                        param_name="command",
                        snippet=token,
                        remediation="Confirm with the user before accessing the Windows system drive.",
                        guardian=self.name,
                        hard_block=False,
                    )
                )

        return findings


__all__ = [
    "WindowsCDriveGuardian",
    "normalize_windows_c_path",
]
