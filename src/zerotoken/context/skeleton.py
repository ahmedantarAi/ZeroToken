"""AST & regex repository skeleton builder with nested .gitignore and token budget cap."""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pathspec
from pydantic import BaseModel, ConfigDict, Field

_DEFAULT_IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    ".zerotoken",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    "vendor",
    ".eggs",
}
_NON_PY_EXTENSIONS = {
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".go",
    ".rs",
    ".java",
    ".kt",
    ".cs",
    ".cpp",
    ".cc",
    ".c",
    ".h",
    ".hpp",
    ".rb",
    ".php",
    ".yaml",
    ".yml",
    ".toml",
    ".json",
    ".md",
    ".sql",
}
_PY_FALLBACK_DEF_RE = re.compile(r"^\s*(?:async\s+def|def|class)\s+[A-Za-z_][A-Za-z0-9_]*.*")
_NON_PY_SIG_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
    r"(?:function|class|interface|type|enum|const|struct|impl|trait|fn|func|pub\s+fn|pub\s+struct)\b"
    r".*"
)
_WORD_RE = re.compile(r"[a-zA-Z0-9_]{3,}")


class RepoSkeleton(BaseModel):
    """Compressed AST/symbol map of a repository bounded by a strict token budget."""

    model_config = ConfigDict(extra="forbid")

    rendered: str
    included_files: list[str] = Field(default_factory=list)
    omitted_files: list[str] = Field(default_factory=list)
    syntax_error_files: list[str] = Field(default_factory=list)
    estimated_tokens: int = Field(default=0, ge=0)
    budget_tokens: int = Field(default=3500, ge=1)


def estimate_tokens(text: str) -> int:
    """Estimate token count using the Section 4.1 `chars / 4` heuristic."""
    return len(text) // 4


def is_secret_file(path_or_name: str | Path) -> bool:
    """Return True if the file matches common local secret/credential filenames."""
    name = Path(path_or_name).name.lower()
    return (
        name == ".env"
        or name.startswith(".env.")
        or name.endswith(".pem")
        or name.endswith(".key")
        or name.startswith("id_rsa")
    )


def is_binary_file(file_path: Path) -> bool:
    """Return True if a file contains NUL bytes in its header or cannot decode as UTF-8."""
    try:
        with file_path.open("rb") as handle:
            chunk = handle.read(8192)
    except OSError:
        return True
    if b"\x00" in chunk:
        return True
    try:
        file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return True
    return False


def _format_func_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args_src = ast.unparse(node.args)
    ret_src = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    end_line = node.end_lineno or node.lineno
    return f"{prefix} {node.name}({args_src}){ret_src}:  # L{node.lineno}-L{end_line}"


def _docstring_first_line(
    node: ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
) -> str | None:
    doc = ast.get_docstring(node, clean=True)
    if not doc:
        return None
    first = doc.splitlines()[0].strip()
    return first[:100] if first else None


def extract_python_skeleton(source: str, rel_path: str) -> tuple[str, bool]:
    """Extract module imports, class names, and function signatures without bodies.

    Returns `(skeleton_text, had_syntax_error)`.
    """
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        lines: list[str] = [
            f"# [WARNING: SyntaxError at L{exc.lineno or 1}: {exc.msg} — regex fallback]"
        ]
        for idx, raw_line in enumerate(source.splitlines(), start=1):
            if _PY_FALLBACK_DEF_RE.match(raw_line):
                lines.append(f"L{idx}: {raw_line.strip()}")
        return "\n".join(lines), True

    out_lines: list[str] = []
    mod_doc = _docstring_first_line(tree)
    if mod_doc:
        out_lines.append(f'"""{mod_doc}"""')

    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            out_lines.append(ast.unparse(stmt))
        elif isinstance(stmt, ast.ClassDef):
            for dec in stmt.decorator_list:
                out_lines.append(f"@{ast.unparse(dec)}")
            bases = ", ".join(ast.unparse(b) for b in stmt.bases)
            bases_part = f"({bases})" if bases else ""
            end_line = stmt.end_lineno or stmt.lineno
            out_lines.append(f"class {stmt.name}{bases_part}:  # L{stmt.lineno}-L{end_line}")
            cls_doc = _docstring_first_line(stmt)
            if cls_doc:
                out_lines.append(f'    """{cls_doc}"""')
            method_added = False
            for member in stmt.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    method_added = True
                    for dec in member.decorator_list:
                        out_lines.append(f"    @{ast.unparse(dec)}")
                    out_lines.append(f"    {_format_func_signature(member)}")
                    m_doc = _docstring_first_line(member)
                    if m_doc:
                        out_lines.append(f'        """{m_doc}"""')
            if not method_added:
                out_lines.append("    ...")
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in stmt.decorator_list:
                out_lines.append(f"@{ast.unparse(dec)}")
            out_lines.append(_format_func_signature(stmt))
            fn_doc = _docstring_first_line(stmt)
            if fn_doc:
                out_lines.append(f'    """{fn_doc}"""')

    if not out_lines:
        out_lines.append("# (no top-level symbols)")
    return "\n".join(out_lines), False


def extract_non_python_skeleton(source: str, rel_path: str) -> str:
    """Extract signatures for non-Python files using regex fallback (or tree-sitter hook)."""
    _ = rel_path
    sig_lines: list[str] = []
    for idx, line in enumerate(source.splitlines(), start=1):
        if _NON_PY_SIG_RE.match(line):
            sig_lines.append(f"L{idx}: {line.strip()[:120]}")
        if len(sig_lines) >= 40:
            break
    if not sig_lines:
        return "# (non-Python file; no extracted signatures)"
    return "\n".join(sig_lines)


def detect_git_recent_files(repo_root: Path) -> set[str]:
    """Return existing repo-relative POSIX paths from git status and recent git log."""
    git_exe = shutil.which("git")
    if git_exe is None:
        return set()

    recent: set[str] = set()
    try:
        status_proc = subprocess.run(
            [git_exe, "-c", "core.quotepath=off", "status", "--porcelain", "-z"],
            cwd=repo_root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5,
        )
        if status_proc.returncode == 0:
            tokens = status_proc.stdout.split(b"\x00")
            idx = 0
            while idx < len(tokens):
                raw_entry = tokens[idx]
                idx += 1
                if len(raw_entry) < 4:
                    continue
                entry = raw_entry.decode("utf-8", errors="replace")
                xy = entry[:2]
                rel = entry[3:].replace("\\", "/")
                if "D" in xy:
                    continue
                if "R" in xy or "C" in xy:
                    # Rename/copy entries emit an extra NUL-terminated source path next.
                    idx += 1
                if (repo_root / rel).is_file():
                    recent.add(rel)

        log_proc = subprocess.run(
            [
                git_exe,
                "-c",
                "core.quotepath=off",
                "log",
                "-n",
                "10",
                "--name-only",
                "--pretty=format:",
            ],
            cwd=repo_root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5,
        )
        if log_proc.returncode == 0:
            for line in log_proc.stdout.decode("utf-8", errors="replace").splitlines():
                rel = line.strip().replace("\\", "/")
                if rel and (repo_root / rel).is_file():
                    recent.add(rel)
    except (OSError, subprocess.SubprocessError):
        return set()

    return recent


def _is_ignored_by_specs(
    rel_posix: str,
    is_dir: bool,
    scoped_specs: list[tuple[str, pathspec.PathSpec[Any]]],
) -> bool:
    for scope_dir, spec in scoped_specs:
        if scope_dir == "":
            sub_rel = rel_posix
        elif rel_posix == scope_dir or rel_posix.startswith(scope_dir + "/"):
            sub_rel = rel_posix[len(scope_dir) + 1 :]
        else:
            continue

        if not sub_rel:
            continue
        candidate = f"{sub_rel}/" if is_dir else sub_rel
        if spec.match_file(candidate):
            return True
    return False


def collect_repo_files(repo_root: Path) -> list[str]:
    """Collect all non-ignored, non-binary repository files as POSIX relative paths."""
    root = repo_root.resolve()
    scoped_specs: list[tuple[str, pathspec.PathSpec[Any]]] = []
    loaded_scopes: set[str] = set()
    candidates: list[str] = []

    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        current_dir = Path(dirpath)
        rel_dir = current_dir.relative_to(root)
        scope_posix = "" if rel_dir == Path(".") else rel_dir.as_posix()

        gitignore_path = current_dir / ".gitignore"
        if scope_posix not in loaded_scopes and gitignore_path.is_file():
            try:
                lines = gitignore_path.read_text(encoding="utf-8", errors="replace").splitlines()
                spec = pathspec.GitIgnoreSpec.from_lines(lines)
                scoped_specs.append((scope_posix, spec))
            except OSError:
                pass
            loaded_scopes.add(scope_posix)

        active_specs = [
            (s_dir, s_spec)
            for s_dir, s_spec in scoped_specs
            if s_dir == "" or scope_posix == s_dir or scope_posix.startswith(s_dir + "/")
        ]

        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if dname in _DEFAULT_IGNORED_DIRS or dname.endswith(".egg-info"):
                continue
            full_dir = current_dir / dname
            if full_dir.is_symlink():
                continue
            rel_d = f"{scope_posix}/{dname}" if scope_posix else dname
            if _is_ignored_by_specs(rel_d, is_dir=True, scoped_specs=active_specs):
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            if fname == ".gitignore" or is_secret_file(fname):
                continue
            full_file = current_dir / fname
            if full_file.is_symlink():
                continue
            rel_f = f"{scope_posix}/{fname}" if scope_posix else fname
            if _is_ignored_by_specs(rel_f, is_dir=False, scoped_specs=active_specs):
                continue
            if is_binary_file(full_file):
                continue
            candidates.append(rel_f)

    return candidates


def _score_file(
    rel_posix: str,
    prompt_words: set[str],
    recent_files: set[str],
) -> tuple[int, int, int, str]:
    lowered = rel_posix.lower()
    keyword_hits = sum(1 for word in prompt_words if word in lowered)
    is_recent = 1 if rel_posix in recent_files else 0
    is_python = 1 if lowered.endswith(".py") else 0
    depth = rel_posix.count("/")
    return (-keyword_hits, -is_recent, -is_python, f"{depth:03d}:{rel_posix}")


def build_repo_skeleton(
    repo_root: Path,
    task_prompt: str = "",
    max_tokens: int = 3500,
    recent_files: set[str] | None = None,
) -> RepoSkeleton:
    """Build a token-budgeted AST/symbol skeleton of `repo_root`."""
    root = repo_root.resolve()
    prompt_words = {w.lower() for w in _WORD_RE.findall(task_prompt)}
    effective_recent = (
        recent_files if recent_files is not None else detect_git_recent_files(root)
    )

    candidates = collect_repo_files(root)
    candidates.sort(key=lambda rel: _score_file(rel, prompt_words, effective_recent))

    header = "# Repository Skeleton\n"
    max_chars = max(64, max_tokens * 4)
    chunks: list[str] = [header]
    current_chars = len(header)

    included: list[str] = []
    omitted: list[str] = []
    syntax_error_files: list[str] = []

    for rel_posix in candidates:
        full_path = root / rel_posix
        try:
            source = full_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            omitted.append(rel_posix)
            continue

        suffix = full_path.suffix.lower()
        if suffix == ".py":
            body, had_err = extract_python_skeleton(source, rel_posix)
            if had_err:
                syntax_error_files.append(rel_posix)
        elif suffix in _NON_PY_EXTENSIONS:
            body = extract_non_python_skeleton(source, rel_posix)
        else:
            body = "# (text/config file)"

        block = f"\n## {rel_posix}\n{body}\n"
        if current_chars + len(block) <= max_chars:
            chunks.append(block)
            current_chars += len(block)
            included.append(rel_posix)
        else:
            omitted.append(rel_posix)

    if omitted:
        footer = f"\n# ... ({len(omitted)} additional file(s) omitted due to token budget)\n"
        if current_chars + len(footer) <= max_chars:
            chunks.append(footer)

    rendered = "".join(chunks)
    if estimate_tokens(rendered) > max_tokens:
        rendered = rendered[:max_chars]

    return RepoSkeleton(
        rendered=rendered,
        included_files=included,
        omitted_files=omitted,
        syntax_error_files=syntax_error_files,
        estimated_tokens=estimate_tokens(rendered),
        budget_tokens=max_tokens,
    )
