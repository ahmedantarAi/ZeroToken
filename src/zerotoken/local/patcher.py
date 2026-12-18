"""Windows-safe atomic Search/Replace patcher with snapshot rollback."""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import tempfile
import textwrap
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from zerotoken.schemas import SearchReplaceBlock

_UTF8_BOM = b"\xef\xbb\xbf"
_LINE_PREFIX_RE = re.compile(r"^L\d+: ")
_FORBIDDEN_DIRS = {".git", ".zerotoken"}
_REDACTED_MARKER = "[REDACTED:"
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


class PatchError(Exception):
    """Base error for patch validation, containment, matching, or I/O failures."""


class PathContainmentError(PatchError):
    """Raised when a patch targets an unsafe or out-of-repo path."""


class PatchEncodingError(PatchError):
    """Raised when a target file cannot be decoded as UTF-8."""


class PatchMatchError(PatchError):
    """Raised when a search block cannot be matched in the target file."""


class AmbiguousMatchError(PatchError):
    """Raised when a search block matches more than one location."""


class EditApplicationRecord(BaseModel):
    """Audit record for a single applied SearchReplaceBlock."""

    model_config = ConfigDict(extra="forbid")

    file_path: str
    action: Literal["edit", "create", "delete"]
    match_mode: Literal["exact", "fuzzy", "create", "delete"]


class PatchResult(BaseModel):
    """Summary of all file changes applied in one patch batch."""

    model_config = ConfigDict(extra="forbid")

    modified_files: list[str] = Field(default_factory=list)
    created_files: list[str] = Field(default_factory=list)
    deleted_files: list[str] = Field(default_factory=list)
    records: list[EditApplicationRecord] = Field(default_factory=list)
    snapshot_dir: str | None = None


def resolve_safe_repo_path(repo_root: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `repo_root`, rejecting Windows & VCS hazards."""
    if not rel_path or not rel_path.strip():
        raise PathContainmentError("File path must not be empty")
    if "\x00" in rel_path:
        raise PathContainmentError(f"Path contains NUL byte: {rel_path!r}")
    if ":" in rel_path:
        raise PathContainmentError(
            f"Drive letters and NTFS alternate data streams are forbidden: {rel_path!r}"
        )
    if rel_path.startswith(("/", "\\")):
        raise PathContainmentError(f"Absolute paths are forbidden: {rel_path!r}")
    if (
        PureWindowsPath(rel_path).is_absolute()
        or PurePosixPath(rel_path).is_absolute()
        or Path(rel_path).is_absolute()
    ):
        raise PathContainmentError(f"Absolute paths are forbidden: {rel_path!r}")

    segments = re.split(r"[\\/]", rel_path)
    for seg in segments:
        if not seg or seg in (".", ".."):
            raise PathContainmentError(f"Unsafe path segment {seg!r} in {rel_path!r}")
        if seg.endswith(".") or seg.endswith(" "):
            raise PathContainmentError(
                f"Trailing dot or space in segment {seg!r} is forbidden on Windows"
            )
        stem = seg.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            raise PathContainmentError(
                f"Windows reserved device name {seg!r} is forbidden: {rel_path!r}"
            )
        if os.path.normcase(seg) in _FORBIDDEN_DIRS:
            raise PathContainmentError(
                f"Modifications inside protected directory {seg!r} are forbidden: {rel_path!r}"
            )

    root = repo_root.resolve()
    candidate = (root / Path(*segments)).resolve()
    if candidate == root or not candidate.is_relative_to(root):
        raise PathContainmentError(f"Path escapes repository root: {rel_path!r}")

    rel_resolved = candidate.relative_to(root)
    for part in rel_resolved.parts:
        if os.path.normcase(part) in _FORBIDDEN_DIRS:
            raise PathContainmentError(
                f"Resolved path enters protected directory {part!r}: {rel_path!r}"
            )

    return candidate


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    """Atomically write bytes via a sibling temp file + `os.replace` with PermissionError retry."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".zt_tmp_", dir=target_path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()

        last_exc: PermissionError | None = None
        for attempt in range(5):
            try:
                os.replace(tmp_path, target_path)
                return
            except PermissionError as exc:
                last_exc = exc
                time.sleep(0.02 * (attempt + 1))
        if last_exc is not None:
            raise last_exc
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _unlink_with_retry(target_path: Path) -> None:
    """Delete a file with brief retry on transient Windows file-lock PermissionError."""
    last_exc: PermissionError | None = None
    for attempt in range(5):
        try:
            target_path.unlink(missing_ok=True)
            return
        except PermissionError as exc:
            last_exc = exc
            time.sleep(0.02 * (attempt + 1))
    if last_exc is not None:
        raise last_exc


def _detect_dominant_line_ending(text: str) -> str:
    crlf_count = text.count("\r\n")
    lf_only_count = text.replace("\r\n", "").count("\n")
    return "\r\n" if crlf_count > lf_only_count else "\n"


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _common_leading_indent(lines: list[str]) -> str:
    indents: list[str] = []
    for line in lines:
        if line.strip():
            stripped = line.lstrip(" \t")
            indents.append(line[: len(line) - len(stripped)])
    if not indents:
        return ""
    prefix = os.path.commonprefix(indents)
    return prefix


def _reindent_lines(text: str, indent: str) -> list[str]:
    if not text:
        return []
    dedented = textwrap.dedent(text)
    lines = dedented.splitlines()
    return [f"{indent}{line}" if line.strip() else "" for line in lines]


def _strip_uniform_line_prefix(text: str) -> str | None:
    lines = text.splitlines()
    non_empty = [line for line in lines if line.strip()]
    if not non_empty:
        return None
    if not all(_LINE_PREFIX_RE.match(line) for line in non_empty):
        return None
    stripped_lines = [
        _LINE_PREFIX_RE.sub("", line, count=1) if line.strip() else "" for line in lines
    ]
    result = "\n".join(stripped_lines)
    if text.endswith("\n"):
        result += "\n"
    return result


def _closest_match_diagnostic(norm_content: str, norm_search: str) -> str:
    content_lines = norm_content.splitlines()
    search_lines = norm_search.splitlines()
    if not content_lines or not search_lines:
        return "Target file is empty."

    window_size = max(1, min(len(search_lines), len(content_lines)))
    scored: list[tuple[float, int, int]] = []
    search_joined = "\n".join(search_lines)
    for idx in range(0, len(content_lines) - window_size + 1):
        window_joined = "\n".join(content_lines[idx : idx + window_size])
        ratio = difflib.SequenceMatcher(None, search_joined, window_joined).ratio()
        scored.append((ratio, idx, idx + window_size))

    scored.sort(key=lambda item: (-item[0], item[1]))
    top_snippets: list[str] = []
    for ratio, start, end in scored[:2]:
        if ratio < 0.2 and top_snippets:
            continue
        snippet = "\n".join(
            f"L{line_no + 1}: {content_lines[line_no]}" for line_no in range(start, end)
        )
        top_snippets.append(f"Candidate L{start + 1}-L{end} (similarity {ratio:.2f}):\n{snippet}")

    return "\n".join(top_snippets)


def _match_and_replace_once(
    norm_content: str,
    norm_search: str,
    norm_replace: str,
    file_path: str,
) -> tuple[str, Literal["exact", "fuzzy"]] | None:
    exact_count = norm_content.count(norm_search)
    if exact_count > 1:
        raise AmbiguousMatchError(
            f"Ambiguous search block in {file_path!r}: matched {exact_count} locations"
        )
    if exact_count == 1:
        pos = norm_content.find(norm_search)
        line_start = norm_content.rfind("\n", 0, pos) + 1
        leading_prefix = norm_content[line_start:pos]
        effective_replace = norm_replace
        if (
            leading_prefix
            and not leading_prefix.strip(" \t")
            and "\n" in norm_replace
            and not norm_search.startswith((" ", "\t"))
        ):
            rep_lines = norm_replace.split("\n")
            adjusted = [rep_lines[0]] + [
                f"{leading_prefix}{ln}" if ln.strip() else ln for ln in rep_lines[1:]
            ]
            effective_replace = "\n".join(adjusted)
        return norm_content.replace(norm_search, effective_replace, 1), "exact"

    search_lines = norm_search.splitlines()
    if not any(line.strip() for line in search_lines):
        return None

    dedented_search = [
        line if line.strip() else ""
        for line in textwrap.dedent("\n".join(search_lines)).splitlines()
    ]
    content_lines = norm_content.splitlines()
    win_len = len(search_lines)
    if win_len > len(content_lines):
        return None

    matched_indices: list[int] = []
    for idx in range(0, len(content_lines) - win_len + 1):
        window = content_lines[idx : idx + win_len]
        dedented_window = [
            line if line.strip() else ""
            for line in textwrap.dedent("\n".join(window)).splitlines()
        ]
        if dedented_window == dedented_search:
            matched_indices.append(idx)

    if len(matched_indices) > 1:
        raise AmbiguousMatchError(
            f"Ambiguous indentation-tolerant match in {file_path!r}: "
            f"matched {len(matched_indices)} locations"
        )
    if len(matched_indices) == 1:
        match_start = matched_indices[0]
        matched_window = content_lines[match_start : match_start + win_len]
        base_indent = _common_leading_indent(matched_window)
        reindented_replace = _reindent_lines(norm_replace, base_indent)
        new_lines = (
            content_lines[:match_start]
            + reindented_replace
            + content_lines[match_start + win_len :]
        )
        new_text = "\n".join(new_lines)
        if norm_content.endswith("\n") and new_text and not new_text.endswith("\n"):
            new_text += "\n"
        elif norm_content.endswith("\n") and not new_text:
            new_text = ""
        return new_text, "fuzzy"

    return None


def _apply_search_replace(
    norm_content: str,
    norm_search: str,
    norm_replace: str,
    file_path: str,
) -> tuple[str, Literal["exact", "fuzzy"]]:
    attempt = _match_and_replace_once(norm_content, norm_search, norm_replace, file_path)
    if attempt is not None:
        return attempt

    stripped_search = _strip_uniform_line_prefix(norm_search)
    if stripped_search is not None:
        stripped_replace = _strip_uniform_line_prefix(norm_replace)
        effective_replace = stripped_replace if stripped_replace is not None else norm_replace
        fallback_attempt = _match_and_replace_once(
            norm_content, stripped_search, effective_replace, file_path
        )
        if fallback_attempt is not None:
            return fallback_attempt

    closest = _closest_match_diagnostic(norm_content, norm_search)
    raise PatchMatchError(
        f"Search block not found in {file_path!r}.\nClosest regions:\n{closest}"
    )


@dataclass
class PatchTransaction:
    """In-memory and optional on-disk rollback handle for an applied patch batch."""

    repo_root: Path
    result: PatchResult
    snapshot_dir: Path | None = None
    _originals: dict[Path, bytes | None] = field(default_factory=dict)
    _created_dirs: list[Path] = field(default_factory=list)
    committed: bool = False
    rolled_back: bool = False
    rollback_errors: list[str] = field(default_factory=list)

    def commit(self) -> None:
        """Mark the transaction committed after verification succeeds."""
        if self.rolled_back:
            raise PatchError("Cannot commit a transaction that has already been rolled back")
        self.committed = True

    def rollback(self) -> list[str]:
        """Best-effort atomic rollback of every touched file and newly created directory."""
        if self.rolled_back:
            return list(self.rollback_errors)

        errors: list[str] = []
        for target_path, original_bytes in reversed(list(self._originals.items())):
            try:
                if original_bytes is None:
                    _unlink_with_retry(target_path)
                else:
                    _atomic_write_bytes(target_path, original_bytes)
            except OSError as exc:
                errors.append(f"{target_path}: {exc}")

        for created_dir in sorted(self._created_dirs, key=lambda p: len(p.parts), reverse=True):
            try:
                if created_dir.exists() and not any(created_dir.iterdir()):
                    created_dir.rmdir()
            except OSError as exc:
                errors.append(f"{created_dir}: {exc}")

        self.rolled_back = True
        self.rollback_errors = errors
        return list(errors)


def compact_diff_for_transactions(
    repo_root: Path,
    txs: Sequence[PatchTransaction],
    max_lines: int = 120,
) -> str:
    """Build a unified diff of earliest-original vs current disk bytes across `txs`."""
    root = repo_root.resolve()
    originals: dict[Path, bytes | None] = {}
    for tx in txs:
        if tx.rolled_back:
            continue
        for path, orig_bytes in tx._originals.items():
            originals.setdefault(path, orig_bytes)

    if not originals:
        return ""

    sorted_items = sorted(
        originals.items(),
        key=lambda item: item[0].relative_to(root).as_posix(),
    )
    diff_lines: list[str] = []
    for path, orig_bytes in sorted_items:
        rel = path.relative_to(root).as_posix()
        old_text = orig_bytes.decode("utf-8", errors="replace") if orig_bytes is not None else ""
        new_text = path.read_bytes().decode("utf-8", errors="replace") if path.is_file() else ""
        diff = list(
            difflib.unified_diff(
                old_text.splitlines(),
                new_text.splitlines(),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                lineterm="",
            )
        )
        diff_lines.extend(diff)
        if len(diff_lines) >= max_lines:
            break

    if len(diff_lines) > max_lines:
        diff_lines = diff_lines[:max_lines] + ["... [diff truncated] ..."]
    return "\n".join(diff_lines)


def changed_files_for_transactions(
    repo_root: Path,
    txs: Sequence[PatchTransaction],
) -> list[str]:
    """Return sorted unique POSIX relative paths touched by non-rolled-back `txs`."""
    _ = repo_root  # Kept for explicit API symmetry with compact_diff_for_transactions
    paths: set[str] = set()
    for tx in txs:
        if tx.rolled_back:
            continue
        for rel in (
            tx.result.modified_files + tx.result.created_files + tx.result.deleted_files
        ):
            paths.add(rel.replace("\\", "/"))
    return sorted(paths)


class RollbackResult(BaseModel):
    """Summary of files restored or removed by `zt rollback <run_id>`."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    snapshot_dir: str
    restored_files: list[str] = Field(default_factory=list)
    deleted_files: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


def _validate_run_id(run_id: str) -> str:
    cleaned = run_id.strip()
    if not cleaned or cleaned != run_id:
        raise PathContainmentError(f"Invalid run_id {run_id!r}")
    if any(ch in cleaned for ch in ("/", "\\", ":", "\x00")) or cleaned in (".", ".."):
        raise PathContainmentError(f"Unsafe run_id {run_id!r}")
    if ".." in cleaned or cleaned.endswith(".") or cleaned.endswith(" "):
        raise PathContainmentError(f"Unsafe run_id {run_id!r}")
    if cleaned.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES:
        raise PathContainmentError(f"Reserved run_id {run_id!r}")
    return cleaned


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save_run_snapshot(
    repo_root: Path,
    run_id: str,
    txs: Sequence[PatchTransaction],
    *,
    state_dir: Path | None = None,
) -> Path | None:
    """Persist earliest pre-run file originals under `<state_dir>/snapshots/<run_id>/`."""
    safe_run_id = _validate_run_id(run_id)
    root = repo_root.resolve()
    originals: dict[Path, bytes | None] = {}
    records: list[dict[str, object]] = []
    for tx in txs:
        if tx.rolled_back:
            continue
        for path, orig_bytes in tx._originals.items():
            originals.setdefault(path, orig_bytes)
        records.extend(rec.model_dump() for rec in tx.result.records)

    if not originals:
        return None

    base_state = state_dir.resolve() if state_dir is not None else (root / ".zerotoken")
    snap_dir = base_state / "snapshots" / safe_run_id
    manifest_originals: dict[str, bool] = {}
    post_run_hashes: dict[str, str | None] = {}

    for target_path, orig_bytes in sorted(
        originals.items(), key=lambda item: item[0].relative_to(root).as_posix()
    ):
        rel_posix = target_path.relative_to(root).as_posix()
        manifest_originals[rel_posix] = orig_bytes is not None
        if orig_bytes is not None:
            backup_path = snap_dir / "files" / Path(*rel_posix.split("/"))
            _atomic_write_bytes(backup_path, orig_bytes)
        post_run_hashes[rel_posix] = (
            _sha256_bytes(target_path.read_bytes()) if target_path.is_file() else None
        )

    manifest = {
        "run_id": safe_run_id,
        "originals": manifest_originals,
        "post_run_hashes": post_run_hashes,
        "records": records,
    }
    _atomic_write_bytes(
        snap_dir / "manifest.json",
        json.dumps(manifest, indent=2).encode("utf-8"),
    )
    return snap_dir


def restore_run_snapshot(
    repo_root: Path,
    run_id: str,
    *,
    state_dir: Path | None = None,
    force: bool = False,
) -> RollbackResult:
    """Restore repository files from `<state_dir>/snapshots/<run_id>/`."""
    safe_run_id = _validate_run_id(run_id)
    root = repo_root.resolve()
    base_state = state_dir.resolve() if state_dir is not None else (root / ".zerotoken")
    snap_dir = base_state / "snapshots" / safe_run_id
    manifest_path = snap_dir / "manifest.json"
    if not snap_dir.is_dir() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"No snapshot found for run_id {safe_run_id!r} at {snap_dir}"
        )

    try:
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PatchError(f"Invalid snapshot manifest {manifest_path}: {exc}") from exc

    originals = raw_manifest.get("originals")
    if not isinstance(originals, dict) or not all(
        isinstance(k, str) and isinstance(v, bool) for k, v in originals.items()
    ):
        raise PatchError(f"Malformed snapshot originals map in {manifest_path}")

    post_run_hashes = raw_manifest.get("post_run_hashes")
    if not force and isinstance(post_run_hashes, dict):
        drifted_files: list[str] = []
        for rel_posix in sorted(originals):
            if rel_posix not in post_run_hashes:
                continue
            expected_hash = post_run_hashes[rel_posix]
            target_path = resolve_safe_repo_path(root, rel_posix)
            actual_hash = (
                _sha256_bytes(target_path.read_bytes()) if target_path.is_file() else None
            )
            if actual_hash != expected_hash:
                drifted_files.append(rel_posix)
        if drifted_files:
            raise PatchError(
                "Refusing rollback: file(s) were modified after the run "
                f"({', '.join(drifted_files)}). Re-run with `--force` to overwrite."
            )

    files_root = (snap_dir / "files").resolve()
    restored_files: list[str] = []
    deleted_files: list[str] = []
    errors: list[str] = []

    for rel_posix, existed_before in sorted(originals.items()):
        target_path = resolve_safe_repo_path(root, rel_posix)
        if existed_before:
            backup_path = (files_root / Path(*rel_posix.split("/"))).resolve()
            if not backup_path.is_relative_to(files_root) or not backup_path.is_file():
                errors.append(f"Missing backup bytes for {rel_posix!r} in {snap_dir}")
                continue
            try:
                _atomic_write_bytes(target_path, backup_path.read_bytes())
                restored_files.append(rel_posix)
            except OSError as exc:
                errors.append(f"{rel_posix}: {exc}")
        else:
            try:
                if target_path.exists():
                    _unlink_with_retry(target_path)
                    deleted_files.append(rel_posix)
                parent = target_path.parent
                while parent != root and parent.exists() and not any(parent.iterdir()):
                    parent.rmdir()
                    parent = parent.parent
            except OSError as exc:
                errors.append(f"{rel_posix}: {exc}")

    return RollbackResult(
        run_id=safe_run_id,
        snapshot_dir=str(snap_dir),
        restored_files=restored_files,
        deleted_files=deleted_files,
        errors=errors,
    )


class SafePatcher:
    """Applies Search/Replace edits atomically within a repository root."""

    def __init__(self, repo_root: Path, run_id: str | None = None) -> None:
        self.repo_root = repo_root.resolve()
        self.run_id = run_id

    def _record_snapshot(
        self,
        tx: PatchTransaction,
        target_path: Path,
        rel_posix: str,
        original_bytes: bytes | None,
    ) -> None:
        if target_path in tx._originals:
            return
        tx._originals[target_path] = original_bytes
        if tx.snapshot_dir is not None and original_bytes is not None:
            backup_path = tx.snapshot_dir / "files" / rel_posix
            _atomic_write_bytes(backup_path, original_bytes)

    def _track_missing_parents(self, tx: PatchTransaction, target_path: Path) -> None:
        missing_dirs: list[Path] = []
        current = target_path.parent
        while current != self.repo_root and not current.exists():
            missing_dirs.append(current)
            current = current.parent
        for d in missing_dirs:
            if d not in tx._created_dirs:
                tx._created_dirs.append(d)

    def apply_edits(
        self,
        edits: list[SearchReplaceBlock],
        snapshot_dir: Path | None = None,
        persist_snapshots: bool = True,
    ) -> PatchTransaction:
        """Apply a batch of edits atomically, rolling back all changes on any error."""
        effective_snapshot_dir: Path | None = None
        if persist_snapshots:
            effective_snapshot_dir = snapshot_dir or (
                self.repo_root
                / ".zerotoken"
                / "snapshots"
                / (self.run_id or uuid.uuid4().hex[:12])
            )

        result = PatchResult(
            snapshot_dir=str(effective_snapshot_dir) if effective_snapshot_dir else None
        )
        tx = PatchTransaction(
            repo_root=self.repo_root,
            result=result,
            snapshot_dir=effective_snapshot_dir,
        )

        modified_set: set[str] = set()
        created_set: set[str] = set()
        deleted_set: set[str] = set()

        try:
            for block in edits:
                if _REDACTED_MARKER in block.replace:
                    raise PatchError(
                        f"Refusing to apply edit to {block.file_path!r}: "
                        f"replace text contains redaction placeholder {_REDACTED_MARKER!r}"
                    )
                target_path = resolve_safe_repo_path(self.repo_root, block.file_path)
                rel_posix = target_path.relative_to(self.repo_root).as_posix()

                if block.action == "create":
                    if target_path.exists():
                        raise PatchError(
                            f"Cannot create {block.file_path!r}: file already exists"
                        )
                    self._record_snapshot(tx, target_path, rel_posix, None)
                    self._track_missing_parents(tx, target_path)
                    norm_content = _normalize_newlines(block.replace)
                    _atomic_write_bytes(target_path, norm_content.encode("utf-8"))
                    created_set.add(rel_posix)
                    result.records.append(
                        EditApplicationRecord(
                            file_path=rel_posix,
                            action="create",
                            match_mode="create",
                        )
                    )
                    continue

                if block.action == "delete":
                    if not target_path.is_file():
                        raise PatchError(
                            f"Cannot delete {block.file_path!r}: file does not exist"
                        )
                    original_bytes = target_path.read_bytes()
                    self._record_snapshot(tx, target_path, rel_posix, original_bytes)
                    _unlink_with_retry(target_path)
                    deleted_set.add(rel_posix)
                    result.records.append(
                        EditApplicationRecord(
                            file_path=rel_posix,
                            action="delete",
                            match_mode="delete",
                        )
                    )
                    continue

                # action == "edit"
                if not target_path.is_file():
                    raise PatchError(f"Cannot edit {block.file_path!r}: file does not exist")

                original_bytes = target_path.read_bytes()
                self._record_snapshot(tx, target_path, rel_posix, original_bytes)

                has_bom = original_bytes.startswith(_UTF8_BOM)
                body_bytes = original_bytes[len(_UTF8_BOM) :] if has_bom else original_bytes
                try:
                    decoded = body_bytes.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise PatchEncodingError(
                        f"File {block.file_path!r} is not valid UTF-8: {exc}"
                    ) from exc

                dominant_nl = _detect_dominant_line_ending(decoded)
                norm_content = _normalize_newlines(decoded)
                norm_search = _normalize_newlines(block.search or "")
                norm_replace = _normalize_newlines(block.replace)

                patched_norm, match_mode = _apply_search_replace(
                    norm_content=norm_content,
                    norm_search=norm_search,
                    norm_replace=norm_replace,
                    file_path=block.file_path,
                )
                output_text = (
                    patched_norm.replace("\n", "\r\n") if dominant_nl == "\r\n" else patched_norm
                )
                output_bytes = (_UTF8_BOM if has_bom else b"") + output_text.encode("utf-8")
                _atomic_write_bytes(target_path, output_bytes)
                modified_set.add(rel_posix)
                result.records.append(
                    EditApplicationRecord(
                        file_path=rel_posix,
                        action="edit",
                        match_mode=match_mode,
                    )
                )

            result.modified_files = sorted(modified_set - created_set - deleted_set)
            result.created_files = sorted(created_set - deleted_set)
            result.deleted_files = sorted(deleted_set)

            if effective_snapshot_dir is not None and tx._originals:
                manifest = {
                    "originals": {
                        path.relative_to(self.repo_root).as_posix(): (data is not None)
                        for path, data in tx._originals.items()
                    },
                    "records": [rec.model_dump() for rec in result.records],
                }
                _atomic_write_bytes(
                    effective_snapshot_dir / "manifest.json",
                    json.dumps(manifest, indent=2).encode("utf-8"),
                )
            return tx
        except Exception as exc:
            rb_errors = tx.rollback()
            if rb_errors:
                raise PatchError(
                    f"{exc} (rollback warnings: {'; '.join(rb_errors)})"
                ) from exc
            raise
