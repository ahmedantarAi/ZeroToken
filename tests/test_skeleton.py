"""Offline unit tests for AST Repo Skeleton builder."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from zerotoken.context.skeleton import build_repo_skeleton, detect_git_recent_files


def test_skeleton_ast_omits_bodies_and_handles_syntax_error(tmp_path: Path) -> None:
    """Python AST extraction omits bodies and gracefully falls back on SyntaxError."""
    good = tmp_path / "app.py"
    good.write_text(
        '"""Core app module."""\n'
        "import os\n\n"
        "class Service:\n"
        '    """Runs tasks."""\n'
        "    def execute(self, name: str) -> int:\n"
        "        secret_impl = 42\n"
        "        return secret_impl\n",
        encoding="utf-8",
    )
    broken = tmp_path / "broken.py"
    broken.write_text(
        "def valid_header(x: int) -> int:\n"
        "    return x\n\n"
        "def broken_header(:\n"
        "    pass\n",
        encoding="utf-8",
    )

    skel = build_repo_skeleton(tmp_path, max_tokens=3500, recent_files=set())
    assert "app.py" in skel.included_files
    assert "broken.py" in skel.syntax_error_files
    assert "class Service:" in skel.rendered
    assert "def execute(self, name: str) -> int:" in skel.rendered
    assert "secret_impl" not in skel.rendered
    assert "SyntaxError" in skel.rendered
    assert "def valid_header(x: int) -> int:" in skel.rendered


def test_skeleton_gitignore_nested_binary_and_ignored_dirs(tmp_path: Path) -> None:
    """Skeleton respects root/nested .gitignore, skips default ignored dirs and binaries."""
    (tmp_path / ".gitignore").write_text("*.log\nignored_dir/\n!keep.log\n", encoding="utf-8")
    (tmp_path / "app.log").write_text("noise\n", encoding="utf-8")
    (tmp_path / "keep.log").write_text("kept\n", encoding="utf-8")

    for d in (".git", ".venv", ".zerotoken", "node_modules", "__pycache__", "ignored_dir"):
        p = tmp_path / d
        p.mkdir()
        (p / "hidden.py").write_text("def nope():\n    pass\n", encoding="utf-8")

    nested = tmp_path / "sub"
    nested.mkdir()
    (nested / ".gitignore").write_text("secret.py\n", encoding="utf-8")
    (nested / "secret.py").write_text("def secret():\n    pass\n", encoding="utf-8")
    (nested / "visible.py").write_text("def ok() -> None:\n    pass\n", encoding="utf-8")

    # Binary file skipped
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02binary")

    # Non-Python regex extraction
    (tmp_path / "client.ts").write_text(
        "export async function fetchData(url: string): Promise<void> {\n  return;\n}\n",
        encoding="utf-8",
    )

    skel = build_repo_skeleton(tmp_path, max_tokens=3500, recent_files=set())
    assert "sub/visible.py" in skel.included_files
    assert "keep.log" in skel.included_files
    assert "client.ts" in skel.included_files
    assert "export async function fetchData" in skel.rendered
    assert "app.log" not in skel.included_files
    assert "sub/secret.py" not in skel.included_files
    assert "blob.bin" not in skel.included_files
    for d in (".git", ".venv", ".zerotoken", "node_modules", "__pycache__", "ignored_dir"):
        assert f"{d}/hidden.py" not in skel.included_files


def test_skeleton_skips_symlink_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Symlinked directories are never traversed by the skeleton walker."""
    real_dir = tmp_path / "real_pkg"
    real_dir.mkdir()
    (real_dir / "mod.py").write_text("def real_fn():\n    pass\n", encoding="utf-8")

    sym_dir = tmp_path / "linked_pkg"
    sym_dir.mkdir()
    (sym_dir / "linked.py").write_text("def linked_fn():\n    pass\n", encoding="utf-8")

    orig_is_symlink = Path.is_symlink
    monkeypatch.setattr(
        Path,
        "is_symlink",
        lambda self: True if self.name == "linked_pkg" else orig_is_symlink(self),
    )

    skel = build_repo_skeleton(tmp_path, max_tokens=3500, recent_files=set())
    assert "real_pkg/mod.py" in skel.included_files
    assert "linked_pkg/linked.py" not in skel.included_files


def test_skeleton_budget_cap_and_prioritization(tmp_path: Path) -> None:
    """Skeleton prioritizes prompt/recent matches and strictly respects max_tokens."""
    for i in range(15):
        (tmp_path / f"filler_{i:02d}.py").write_text(
            f"def filler_func_{i}(arg_a: int, arg_b: str) -> bool:\n    return True\n",
            encoding="utf-8",
        )
    (tmp_path / "auth_service.py").write_text(
        "def authenticate_user(token: str) -> bool:\n    return True\n",
        encoding="utf-8",
    )

    skel = build_repo_skeleton(
        tmp_path,
        task_prompt="fix authenticate token in auth_service",
        max_tokens=180,
        recent_files=set(),
    )
    assert skel.estimated_tokens <= 180
    assert "auth_service.py" in skel.included_files
    assert len(skel.omitted_files) > 0


def test_detect_git_recent_files_filters_deleted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """detect_git_recent_files parses porcelain -z and drops deleted files from git log."""
    (tmp_path / "kept.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "renamed_new.py").write_text("y = 2\n", encoding="utf-8")

    monkeypatch.setattr("zerotoken.context.skeleton.shutil.which", lambda cmd: "git.exe")

    def _fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if "status" in cmd:
            payload = (
                b" M kept.py\x00"
                b" D deleted_file.py\x00"
                b"R  renamed_new.py\x00renamed_old.py\x00"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr=b"")
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=b"kept.py\nghost_deleted.py\n",
            stderr=b"",
        )

    monkeypatch.setattr("zerotoken.context.skeleton.subprocess.run", _fake_run)
    recent = detect_git_recent_files(tmp_path)
    assert recent == {"kept.py", "renamed_new.py"}


def test_skeleton_excludes_secret_files(tmp_path: Path) -> None:
    """collect_repo_files and build_repo_skeleton exclude .env, .pem, .key, and id_rsa*."""
    from zerotoken.context.skeleton import collect_repo_files

    (tmp_path / "app.py").write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
    for secret_name in (
        ".env",
        ".env.local",
        ".env.production",
        "server.pem",
        "tls.key",
        "id_rsa",
        "id_rsa.pub",
    ):
        (tmp_path / secret_name).write_text("SECRET_VALUE=topsecret123\n", encoding="utf-8")

    files = collect_repo_files(tmp_path)
    assert files == ["app.py"]

    skel = build_repo_skeleton(tmp_path, max_tokens=3500, recent_files=set())
    assert skel.included_files == ["app.py"]
    assert "SECRET_VALUE" not in skel.rendered
    for secret_name in (".env", ".env.local", "server.pem", "tls.key", "id_rsa"):
        assert secret_name not in skel.rendered
