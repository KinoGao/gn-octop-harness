"""Built-in tool: ``batch_probe_files``.

Concurrently probes 3+ unfamiliar workspace files through :class:`BackendWorkspace`
and returns ONLY a compact local summary table (readability/errors, schema/headers,
row/line counts, and detected date ranges) instead of flooding LLM context with
dozens of sequential ``read_file`` calls and raw dumps.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain_core.tools import tool
from langgraph.types import interrupt

from octop_harness.middleware.filesystem_guard import _check_fs_permission
from octop_harness.middleware.skill_filter import disabled_skill_block_reason

if TYPE_CHECKING:
    from deepagents.middleware.filesystem import FilesystemPermission

    from octop_harness.backends.workspace import BackendWorkspace

_MAX_FILES_LIMIT = 30
_MAX_CONCURRENCY = 6
_MAX_SCAN_BYTES = 256 * 1024
_MAX_XLSX_ROWS = 500
_MAX_COLUMNS = 30
_MAX_SHEETS = 10
_MAX_HEADINGS = 10
_MAX_RESULT_CHARS = 12_000

_CSV_EXTS = frozenset({".csv", ".tsv"})
_XLSX_EXTS = frozenset({".xlsx", ".xlsm"})
_JSON_EXTS = frozenset({".json", ".jsonl", ".ndjson"})
_TEXT_EXTS = frozenset(
    {
        ".md",
        ".markdown",
        ".txt",
        ".log",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".xml",
        ".html",
        ".htm",
        ".sql",
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".go",
        ".rs",
        ".java",
        ".sh",
        ".ps1",
        ".bat",
        ".cmd",
    }
)

_DATE_RE = re.compile(
    r"(?<!\d)(?P<y>(?:19|20)\d{2})[-/年.](?P<m>0?[1-9]|1[0-2])[-/月.](?P<d>0?[1-9]|[12]\d|3[01])(?![0-9])"
)
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,4})\s+(.+?)\s*#*\s*$")


def _extract_date_bounds(text: str) -> tuple[str | None, str | None]:
    dates: list[str] = []
    for m in _DATE_RE.finditer(text):
        y, mo, d = int(m.group("y")), int(m.group("m")), int(m.group("d"))
        dates.append(f"{y:04d}-{mo:02d}-{d:02d}")
    if not dates:
        return None, None
    return min(dates), max(dates)


def _decode_bytes(data: bytes) -> tuple[str, str]:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace"), "utf-8-replace"


def _probe_csv(data: bytes, *, is_tsv: bool) -> dict[str, Any]:
    sample = data[:_MAX_SCAN_BYTES]
    text, encoding = _decode_bytes(sample)
    delimiter = "\t" if is_tsv else ","
    if not is_tsv:
        first_line = text.splitlines()[0] if text else ""
        if first_line.count(";") > first_line.count(",") and first_line.count(";") > 0:
            delimiter = ";"
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    rows: list[list[str]] = []
    for row in reader:
        if any(cell.strip() for cell in row):
            rows.append(row)
        if len(rows) >= 1000:
            break
    columns = [c.strip()[:60] for c in (rows[0] if rows else [])[:_MAX_COLUMNS]]
    row_count = max(0, len(rows) - 1)
    min_date, max_date = _extract_date_bounds(text)
    out: dict[str, Any] = {
        "kind": "tsv" if is_tsv else "csv",
        "encoding": encoding,
        "delimiter": delimiter,
        "column_count": len(rows[0]) if rows else 0,
        "columns": columns,
        "row_count": row_count,
        "truncated_scan": len(data) > _MAX_SCAN_BYTES or len(rows) >= 1000,
    }
    if min_date:
        out["min_date"] = min_date
    if max_date:
        out["latest_date"] = max_date
    return out


def _probe_xlsx_sheet(ws: Any, sheet_name: str) -> tuple[dict[str, Any], list[str]]:
    headers: list[str] = []
    row_count = 0
    sheet_dates: list[str] = []
    for idx, row in enumerate(ws.iter_rows(values_only=True)):
        if idx >= _MAX_XLSX_ROWS:
            break
        if not any(v is not None and str(v).strip() != "" for v in row):
            continue
        if not headers:
            headers = [str(v).strip()[:60] for v in row[:_MAX_COLUMNS] if v is not None]
            continue
        row_count += 1
        row_text = " ".join(
            cell.isoformat()[:10] if hasattr(cell, "isoformat") else str(cell)
            for cell in row[:_MAX_COLUMNS]
            if cell is not None
        )
        lo, hi = _extract_date_bounds(row_text)
        if lo:
            sheet_dates.append(lo)
        if hi:
            sheet_dates.append(hi)
    entry: dict[str, Any] = {
        "name": sheet_name,
        "columns": headers,
        "sampled_rows": row_count,
    }
    if sheet_dates:
        entry["latest_date"] = max(sheet_dates)
    return entry, sheet_dates


def _probe_xlsx(data: bytes) -> dict[str, Any]:
    try:
        import openpyxl  # type: ignore[import-untyped]
    except ImportError:
        return {
            "kind": "xlsx",
            "status": "binary_unparsed",
            "note": "openpyxl is not installed; use a temp script if Excel parsing is needed",
        }

    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        sheets: list[dict[str, Any]] = []
        all_dates: list[str] = []
        for sheet_name in wb.sheetnames[:_MAX_SHEETS]:
            entry, sheet_dates = _probe_xlsx_sheet(wb[sheet_name], sheet_name)
            sheets.append(entry)
            all_dates.extend(sheet_dates)
        out: dict[str, Any] = {
            "kind": "xlsx",
            "sheet_count": len(wb.sheetnames),
            "sheets": sheets,
        }
        if all_dates:
            out["latest_date"] = max(all_dates)
        return out
    finally:
        wb.close()


def _probe_jsonl_text(text: str) -> dict[str, Any]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    keys: list[str] = []
    for ln in lines[:20]:
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            for k in obj:
                if k not in keys and len(keys) < _MAX_COLUMNS:
                    keys.append(str(k)[:60])
    return {"structure": "ndjson", "sampled_records": len(lines), "keys": keys}


def _probe_json_doc(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return {"status": "error", "parse_error": str(exc)[:120]}
    if isinstance(parsed, dict):
        return {
            "structure": "object",
            "keys": [str(k)[:60] for k in list(parsed.keys())[:_MAX_COLUMNS]],
            "key_count": len(parsed),
        }
    if isinstance(parsed, list):
        out: dict[str, Any] = {"structure": "array", "record_count": len(parsed)}
        if parsed and isinstance(parsed[0], dict):
            out["item_keys"] = [str(k)[:60] for k in list(parsed[0].keys())[:_MAX_COLUMNS]]
        return out
    return {"structure": type(parsed).__name__}


def _probe_json(data: bytes, *, is_jsonl: bool) -> dict[str, Any]:
    sample = data[:_MAX_SCAN_BYTES]
    text, encoding = _decode_bytes(sample)
    min_date, max_date = _extract_date_bounds(text)
    out: dict[str, Any] = {"kind": "jsonl" if is_jsonl else "json", "encoding": encoding}
    out.update(_probe_jsonl_text(text) if is_jsonl else _probe_json_doc(text))
    if min_date:
        out["min_date"] = min_date
    if max_date:
        out["latest_date"] = max_date
    return out


def _probe_text(data: bytes, *, ext: str) -> dict[str, Any]:
    sample = data[:_MAX_SCAN_BYTES]
    text, encoding = _decode_bytes(sample)
    lines = text.splitlines()
    headings: list[str] = []
    preview = ""
    for ln in lines[:200]:
        stripped = ln.strip()
        if not stripped:
            continue
        if not preview:
            preview = stripped[:120]
        if ext in {".md", ".markdown"} and len(headings) < _MAX_HEADINGS:
            m = _HEADING_RE.match(ln)
            if m:
                headings.append(m.group(2).strip()[:80])
    min_date, max_date = _extract_date_bounds(text)
    out: dict[str, Any] = {
        "kind": "text",
        "encoding": encoding,
        "line_count": len(lines),
        "truncated_scan": len(data) > _MAX_SCAN_BYTES,
    }
    if headings:
        out["headings"] = headings
    if preview:
        out["preview"] = preview
    if min_date:
        out["min_date"] = min_date
    if max_date:
        out["latest_date"] = max_date
    return out


def _summarize_bytes(path: str, data: bytes) -> dict[str, Any]:
    ext = Path(path).suffix.lower()
    base: dict[str, Any] = {
        "path": path,
        "status": "ok",
        "size_bytes": len(data),
    }
    try:
        if ext in _CSV_EXTS:
            base.update(_probe_csv(data, is_tsv=ext == ".tsv"))
        elif ext in _XLSX_EXTS:
            base.update(_probe_xlsx(data))
        elif ext in _JSON_EXTS:
            base.update(_probe_json(data, is_jsonl=ext in {".jsonl", ".ndjson"}))
        elif ext in _TEXT_EXTS or (b"\x00" not in data[:4096]):
            base.update(_probe_text(data, ext=ext))
        else:
            base["kind"] = ext.lstrip(".") or "binary"
            base["status"] = "binary_unparsed"
    except Exception as exc:  # single bad file never fails the batch
        base["status"] = "error"
        base["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    return base


def _probe_single(workspace: BackendWorkspace, path: str) -> dict[str, Any]:
    cleaned = str(path or "").strip()
    if not cleaned:
        return {"path": path, "status": "error", "error": "empty path"}
    try:
        data = workspace.download_bytes(cleaned)
    except PermissionError as exc:
        return {"path": cleaned, "status": "forbidden", "error": str(exc)[:160]}
    except Exception as exc:  # isolate per-file errors
        msg = str(exc)
        low = msg.lower()
        status = "forbidden" if ("403" in low or "permission" in low or "denied" in low) else "error"
        return {"path": cleaned, "status": status, "error": msg[:160]}
    if data is None:
        return {"path": cleaned, "status": "not_found"}
    return _summarize_bytes(cleaned, data)


def _discover_directory_files(workspace: BackendWorkspace, directory: str, limit: int) -> list[str]:
    entries = workspace.list_dir(directory or ".")
    if not entries:
        return []
    out: list[str] = []
    for entry in entries:
        is_dir = bool(entry.get("is_dir")) if isinstance(entry, dict) else bool(getattr(entry, "is_dir", False))
        if is_dir:
            continue
        p = str(entry.get("path") if isinstance(entry, dict) else getattr(entry, "path", "") or "").strip()
        if p:
            out.append(p)
            if len(out) >= limit:
                break
    return out


def build_batch_probe_files_tool(
    workspace: BackendWorkspace,
    *,
    permissions: list[FilesystemPermission] | None = None,
    skills_disabled: frozenset[str] = frozenset(),
) -> Any:
    """Return read-only ``batch_probe_files`` with workspace read policies.

    Directory discovery and each file are checked before dispatching worker
    threads. Interrupt rules use the normal approve/reject HITL protocol.
    """

    def _access_error(path: str) -> dict[str, Any] | None:
        try:
            candidates = workspace._read_path_candidates(path)
        except (OSError, ValueError) as exc:
            return {"path": path, "status": "forbidden", "error": str(exc)[:160]}
        for candidate in candidates:
            reason = disabled_skill_block_reason(
                candidate, disabled=skills_disabled, system_files_path=workspace.system_files_path
            )
            if reason:
                return {"path": path, "status": "forbidden", "error": reason}
        mode = _check_fs_permission(permissions or [], "read", candidates)
        if mode == "allow":
            return None
        if mode == "interrupt":
            response = interrupt(
                {
                    "action_requests": [
                        {
                            "name": "batch_probe_files",
                            "args": {"paths": [path]},
                            "description": f"Approve filesystem read access to {path!r}.",
                        }
                    ],
                    "review_configs": [
                        {"action_name": "batch_probe_files", "allowed_decisions": ["approve", "reject"]}
                    ],
                }
            )
            decisions = response.get("decisions") if isinstance(response, dict) else None
            if (
                isinstance(decisions, list)
                and len(decisions) == 1
                and isinstance(decisions[0], dict)
                and decisions[0].get("type") == "approve"
            ):
                return None
        return {"path": path, "status": "forbidden", "error": f"Error: permission denied for read on {path}"}

    @tool(response_format="content_and_artifact")
    async def batch_probe_files(
        paths: list[str] | None = None,
        directory: str | None = None,
        max_files: int = 20,
    ) -> tuple[str, dict[str, Any]]:
        """Concurrently probe multiple workspace files and return ONLY a compact summary table.

        Use this instead of looping ``read_file`` when inspecting 3+ unfamiliar files
        (CSV/TSV/XLSX/JSON/JSONL/Markdown/text/logs). Locally inspects readability,
        column headers / JSON keys / Markdown headings, row or line counts, and
        detected date ranges without flooding context with raw file payloads.

        Args:
            paths: Workspace-relative file paths to probe (up to 30).
            directory: Optional directory to auto-discover files when ``paths`` is omitted.
            max_files: Maximum files to probe (default 20, max 30).
        """
        cap = max(1, min(int(max_files or 20), _MAX_FILES_LIMIT))
        targets: list[str] = []
        directory_error: dict[str, Any] | None = None
        if paths:
            seen: set[str] = set()
            for p in paths:
                text = str(p or "").strip()
                if text and text not in seen:
                    seen.add(text)
                    targets.append(text)
                    if len(targets) >= cap:
                        break
        else:
            search_dir = directory or "."
            directory_error = _access_error(search_dir)
            if directory_error is None:
                targets = await asyncio.to_thread(_discover_directory_files, workspace, search_dir, cap)

        sem = asyncio.Semaphore(_MAX_CONCURRENCY)
        checked = [(path, _access_error(path)) for path in targets]

        async def _run(p: str, denied: dict[str, Any] | None) -> dict[str, Any]:
            if denied is not None:
                return denied
            async with sem:
                return await asyncio.to_thread(_probe_single, workspace, p)

        results = list(await asyncio.gather(*(_run(path, denied) for path, denied in checked)))
        if directory_error is not None:
            results.append(directory_error)
        success = bool(results) and all(result.get("status") == "ok" for result in results)
        summary = {
            "status": "success" if success else "error",
            "probed": len(results),
            "readable": sum(1 for r in results if r.get("status") == "ok"),
            "forbidden": sum(1 for r in results if r.get("status") == "forbidden"),
            "not_found": sum(1 for r in results if r.get("status") == "not_found"),
            "errors": sum(1 for r in results if r.get("status") == "error"),
            "files": results,
        }
        encoded = json.dumps(summary, ensure_ascii=False)
        if len(encoded) > _MAX_RESULT_CHARS:
            encoded = encoded[:_MAX_RESULT_CHARS] + "\n... (batch_probe_files summary truncated)"
        return encoded, {"outcome": "success" if success else "error"}

    batch_probe_files.metadata = {"read_only": True}
    batch_probe_files.handle_tool_error = str
    return batch_probe_files


__all__ = ["build_batch_probe_files_tool"]
