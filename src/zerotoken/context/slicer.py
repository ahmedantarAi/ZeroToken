"""Surgical per-subtask file and local-import context slicer for SLMs."""

from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from zerotoken.context.skeleton import estimate_tokens, extract_python_skeleton, is_secret_file
from zerotoken.local.patcher import resolve_safe_repo_path
from zerotoken.schemas import SubTask

_KEYWORD_RE = re.compile(r"[a-zA-Z0-9_]{3,}")


class ContextSlice(BaseModel):
    """Minimal prompt context bundle built for a single local SubTask."""

    model_config = ConfigDict(extra="forbid")

    subtask_id: str
    target_files: list[str] = Field(default_factory=list)
    imported_signature_files: list[str] = Field(default_factory=list)
    test_files: list[str] = Field(default_factory=list)
    rendered: str
    estimated_tokens: int = Field(default=0, ge=0)
    truncated: bool = False


def _number_lines(lines: list[str], start_line: int = 1) -> str:
    return "\n".join(
        f"L{idx}: {line}" for idx, line in enumerate(lines, start=start_line)
    )


def _extract_keywords(subtask: SubTask) -> set[str]:
    text = " ".join(
        [subtask.title, subtask.instructions, *subtask.acceptance_criteria]
    )
    return {w.lower() for w in _KEYWORD_RE.findall(text)}


def _window_oversized_file(
    source: str,
    is_python: bool,
    keywords: set[str],
    char_budget: int,
) -> str:
    lines = source.splitlines()
    total = len(lines)
    if total == 0:
        return ""

    anchor_lines: set[int] = {1}
    for idx, line in enumerate(lines, start=1):
        lowered = line.lower()
        if any(kw in lowered for kw in keywords):
            anchor_lines.add(idx)

    if is_python:
        try:
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    name_match = node.name.lower() in keywords or not keywords
                    if name_match or len(anchor_lines) < 5:
                        anchor_lines.add(node.lineno)
        except SyntaxError:
            pass

    if len(anchor_lines) <= 1 and total > 30:
        anchor_lines.add(max(1, total - 15))

    raw_windows = [
        (max(1, line - 4), min(total, line + 12)) for line in sorted(anchor_lines)
    ]
    merged: list[list[int]] = []
    for start, end in raw_windows:
        if merged and start <= merged[-1][1] + 2:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    parts: list[str] = []
    used_chars = 0
    prev_end = 0

    for start, end in merged:
        gap_note = (
            f"# ... [truncated lines {prev_end + 1}-{start - 1}] ...\n"
            if start > prev_end + 1
            else ""
        )
        segment = _number_lines(lines[start - 1 : end], start_line=start) + "\n"
        addition = gap_note + segment
        if used_chars + len(addition) <= char_budget:
            parts.append(addition)
            used_chars += len(addition)
            prev_end = end
        else:
            remaining = char_budget - used_chars
            if remaining > 80:
                parts.append(addition[:remaining] + "\n# ... [truncated] ...\n")
                prev_end = end
            break

    if prev_end < total:
        tail_note = f"# ... [truncated lines {prev_end + 1}-{total}] ...\n"
        if used_chars + len(tail_note) <= char_budget:
            parts.append(tail_note)

    if not parts:
        return source[: max(64, char_budget)]
    return "".join(parts).rstrip("\n")


def _resolve_module_to_file(
    repo_root: Path,
    source_file: Path,
    module_name: str | None,
    level: int,
) -> list[Path]:
    search_bases: list[Path] = []
    if level > 0:
        base_dir = source_file.parent
        for _ in range(level - 1):
            base_dir = base_dir.parent
        search_bases.append(base_dir)
    else:
        search_bases.append(repo_root)
        src_dir = repo_root / "src"
        if src_dir.is_dir():
            search_bases.append(src_dir)

    candidates: list[Path] = []
    mod_parts = module_name.split(".") if module_name else []
    for base in search_bases:
        if mod_parts:
            mod_file = base.joinpath(*mod_parts).with_suffix(".py")
            pkg_init = base.joinpath(*mod_parts, "__init__.py")
            for p in (mod_file, pkg_init):
                if p.is_file() and p.resolve().is_relative_to(repo_root):
                    candidates.append(p.resolve())
        elif level > 0:
            pkg_init = base / "__init__.py"
            if pkg_init.is_file() and pkg_init.resolve().is_relative_to(repo_root):
                candidates.append(pkg_init.resolve())
    return candidates


def _find_local_imports(repo_root: Path, target_path: Path, source: str) -> list[Path]:
    try:
        tree = ast.parse(source, filename=str(target_path))
    except SyntaxError:
        return []

    found: list[Path] = []
    seen: set[Path] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for match in _resolve_module_to_file(repo_root, target_path, alias.name, 0):
                    if match not in seen:
                        seen.add(match)
                        found.append(match)
        elif isinstance(node, ast.ImportFrom):
            for match in _resolve_module_to_file(
                repo_root, target_path, node.module, node.level
            ):
                if match not in seen:
                    seen.add(match)
                    found.append(match)
            if node.module:
                for alias in node.names:
                    sub_mod = f"{node.module}.{alias.name}"
                    for match in _resolve_module_to_file(
                        repo_root, target_path, sub_mod, node.level
                    ):
                        if match not in seen:
                            seen.add(match)
                            found.append(match)
    return found


def _find_matching_test_files(repo_root: Path, target_path: Path) -> list[Path]:
    stem = target_path.stem
    if stem.startswith("test_") or stem.endswith("_test") or stem == "__init__":
        return []

    candidates = [
        repo_root / "tests" / f"test_{stem}.py",
        repo_root / "tests" / f"{stem}_test.py",
        target_path.parent / f"test_{stem}.py",
    ]
    found: list[Path] = []
    for candidate in candidates:
        if candidate.is_file():
            resolved = candidate.resolve()
            if resolved.is_relative_to(repo_root) and resolved not in found:
                found.append(resolved)
    return found


def build_context_slice(
    repo_root: Path,
    subtask: SubTask,
    max_tokens: int = 6000,
    *,
    extra_target_files: Sequence[str] = (),
) -> ContextSlice:
    """Build a minimal, line-numbered context slice for a local SubTask."""
    root = repo_root.resolve()
    max_chars = max(256, max_tokens * 4)
    keywords = _extract_keywords(subtask)

    criteria_block = "\n".join(f"- {c}" for c in subtask.acceptance_criteria) or "- None listed"
    header = (
        f"# SubTask {subtask.id}: {subtask.title}\n"
        f"Capability: {subtask.capability}\n"
        f"Verification: {subtask.verification_cmd or 'None'}\n\n"
        f"## Instructions\n{subtask.instructions}\n\n"
        f"## Acceptance Criteria\n{criteria_block}\n"
    )

    sections: list[str] = [header]
    used_chars = len(header)
    truncated = False

    resolved_targets: list[tuple[str, Path, bool]] = []
    target_rel_list: list[str] = []
    target_resolved_set: set[Path] = set()

    for raw_target, is_ancestor in [
        *((p, False) for p in subtask.target_files),
        *((p, True) for p in extra_target_files),
    ]:
        safe_path = resolve_safe_repo_path(root, raw_target)
        if safe_path in target_resolved_set:
            continue
        rel_posix = safe_path.relative_to(root).as_posix()
        if is_secret_file(safe_path):
            section_title = (
                "Upstream Ancestor File (Excluded Secret)"
                if is_ancestor
                else "Target File (Excluded Secret)"
            )
            secret_note = (
                f"\n## {section_title}: {rel_posix}\n"
                "# [EXCLUDED SECRET FILE — contents never read]\n"
            )
            if used_chars + len(secret_note) <= max_chars:
                sections.append(secret_note)
                used_chars += len(secret_note)
            continue
        resolved_targets.append((rel_posix, safe_path, is_ancestor))
        if not is_ancestor:
            target_rel_list.append(rel_posix)
        target_resolved_set.add(safe_path)

    # Reserve at least 20% of budget for imports/tests when remaining files are large
    target_total_budget = max(256, int((max_chars - used_chars) * 0.78))
    per_target_budget = (
        max(256, target_total_budget // max(1, len(resolved_targets)))
        if resolved_targets
        else 0
    )

    discovered_imports: list[Path] = []
    discovered_tests: list[Path] = []

    for rel_posix, target_path, is_ancestor in resolved_targets:
        file_label = (
            "Upstream Ancestor File (Editable on Repair)" if is_ancestor else "Target File"
        )
        trunc_label = (
            "Upstream Ancestor File (Truncated)" if is_ancestor else "Target File (Truncated)"
        )
        if not target_path.is_file():
            block = f"\n## {file_label}: {rel_posix}\n# [NEW FILE — does not exist yet]\n"
            if used_chars + len(block) <= max_chars:
                sections.append(block)
                used_chars += len(block)
            continue

        try:
            source = target_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        is_python = target_path.suffix.lower() == ".py"
        if is_python:
            for imp in _find_local_imports(root, target_path, source):
                if (
                    not is_secret_file(imp)
                    and imp not in target_resolved_set
                    and imp not in discovered_imports
                ):
                    discovered_imports.append(imp)
            for tst in _find_matching_test_files(root, target_path):
                if (
                    not is_secret_file(tst)
                    and tst not in target_resolved_set
                    and tst not in discovered_tests
                ):
                    discovered_tests.append(tst)

        numbered = _number_lines(source.splitlines(), start_line=1)
        full_block = f"\n## {file_label}: {rel_posix}\n{numbered}\n"

        allowed_chars = min(per_target_budget, max_chars - used_chars)
        if len(full_block) <= allowed_chars:
            sections.append(full_block)
            used_chars += len(full_block)
        else:
            truncated = True
            header_line = f"\n## {trunc_label}: {rel_posix}\n"
            inner_budget = max(120, allowed_chars - len(header_line) - 2)
            windowed = _window_oversized_file(
                source=source,
                is_python=is_python,
                keywords=keywords,
                char_budget=inner_budget,
            )
            block = f"{header_line}{windowed}\n"
            if used_chars + len(block) <= max_chars:
                sections.append(block)
                used_chars += len(block)

    imported_rel_files: list[str] = []
    for imp_path in discovered_imports:
        rel_imp = imp_path.relative_to(root).as_posix()
        try:
            imp_source = imp_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        skel, _ = extract_python_skeleton(imp_source, rel_imp)
        imp_block = f"\n## Imported Signatures: {rel_imp}\n{skel}\n"
        if used_chars + len(imp_block) <= max_chars:
            sections.append(imp_block)
            used_chars += len(imp_block)
            imported_rel_files.append(rel_imp)
        else:
            truncated = True
            break

    test_rel_files: list[str] = []
    for test_path in discovered_tests:
        rel_test = test_path.relative_to(root).as_posix()
        try:
            test_source = test_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        numbered_test = _number_lines(test_source.splitlines(), start_line=1)
        test_block = f"\n## Related Test Snippet: {rel_test}\n{numbered_test}\n"
        remaining = max_chars - used_chars
        if len(test_block) <= remaining:
            sections.append(test_block)
            used_chars += len(test_block)
            test_rel_files.append(rel_test)
        elif remaining > 160:
            truncated = True
            clipped = _number_lines(test_source.splitlines()[:25], start_line=1)
            clipped_block = (
                f"\n## Related Test Snippet (Truncated): {rel_test}\n"
                f"{clipped[: remaining - 80]}\n# ... [truncated] ...\n"
            )
            if used_chars + len(clipped_block) <= max_chars:
                sections.append(clipped_block)
                used_chars += len(clipped_block)
                test_rel_files.append(rel_test)
            break
        else:
            truncated = True
            break

    rendered = "".join(sections)
    if estimate_tokens(rendered) > max_tokens:
        rendered = rendered[:max_chars]
        truncated = True

    return ContextSlice(
        subtask_id=subtask.id,
        target_files=target_rel_list,
        imported_signature_files=imported_rel_files,
        test_files=test_rel_files,
        rendered=rendered,
        estimated_tokens=estimate_tokens(rendered),
        truncated=truncated,
    )
