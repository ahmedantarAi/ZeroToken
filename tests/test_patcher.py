"""Offline unit tests for Windows-safe atomic Search/Replace patching and rollback."""

from __future__ import annotations

from pathlib import Path

import pytest

from zerotoken.local.patcher import (
    AmbiguousMatchError,
    PatchEncodingError,
    PatchError,
    PatchMatchError,
    PathContainmentError,
    SafePatcher,
    resolve_safe_repo_path,
    restore_run_snapshot,
    save_run_snapshot,
)
from zerotoken.schemas import SearchReplaceBlock


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "../outside.py",
        "src/../../outside.py",
        "/etc/passwd",
        "\\Windows\\System32\\drivers\\etc\\hosts",
        "C:\\temp\\evil.py",
        "C:relative_drive.py",
        "src/app.py:ads_stream",
        ".git/config",
        ".GIT/HEAD",
        ".zerotoken/telemetry.db",
        "src/.ZeroToken/evil.txt",
        "CON",
        "src/nul.py",
        "COM1.txt",
        "lpt9",
        "src/trailing_dot.",
        "src/trailing_space ",
        "has\x00null.py",
    ],
)
def test_path_containment_rejects_unsafe_paths(tmp_path: Path, bad_path: str) -> None:
    """resolve_safe_repo_path blocks escapes, VCS/state dirs, ADS, and Windows device names."""
    with pytest.raises(PathContainmentError):
        resolve_safe_repo_path(tmp_path, bad_path)


def test_patcher_exact_crlf_lf_and_bom_preservation(tmp_path: Path) -> None:
    """SafePatcher preserves UTF-8 BOM and dominant CRLF/LF line endings transparently."""
    crlf_file = tmp_path / "crlf_mod.py"
    crlf_file.write_bytes(b"\xef\xbb\xbfdef greet():\r\n    return 'hi'\r\n")

    lf_file = tmp_path / "lf_mod.py"
    lf_file.write_bytes(b"def bye():\n    return 'bye'\n")

    patcher = SafePatcher(tmp_path, run_id="run-test-1")
    tx = patcher.apply_edits(
        [
            SearchReplaceBlock(
                file_path="crlf_mod.py",
                action="edit",
                search="def greet():\n    return 'hi'",
                replace="def greet():\n    return 'hello'",
            ),
            SearchReplaceBlock(
                file_path="lf_mod.py",
                action="edit",
                search="def bye():\r\n    return 'bye'",
                replace="def bye():\r\n    return 'goodbye'",
            ),
        ]
    )
    tx.commit()

    assert tx.committed is True
    assert crlf_file.read_bytes() == b"\xef\xbb\xbfdef greet():\r\n    return 'hello'\r\n"
    assert lf_file.read_bytes() == b"def bye():\n    return 'goodbye'\n"
    assert (tmp_path / ".zerotoken" / "snapshots" / "run-test-1" / "manifest.json").is_file()


def test_patcher_dedent_fuzzy_and_line_prefix_fallback(tmp_path: Path) -> None:
    """Dedent fuzzy matcher preserves relative indent, rejects inner drift, and strips L-prefix."""
    target = tmp_path / "nested.py"
    target.write_text(
        "class Box:\n"
        "    def area(self, w: int, h: int) -> int:\n"
        "        val = w * h\n"
        "        return val\n",
        encoding="utf-8",
    )

    patcher = SafePatcher(tmp_path)
    # Different outer indent (0 vs 4), identical relative inner indent -> matches & re-indents
    tx1 = patcher.apply_edits(
        [
            SearchReplaceBlock(
                file_path="nested.py",
                action="edit",
                search="def area(self, w: int, h: int) -> int:\n    val = w * h\n    return val",
                replace="def area(self, w: int, h: int) -> int:\n    return w * h",
            )
        ],
        persist_snapshots=False,
    )
    assert tx1.result.records[0].match_mode == "fuzzy"
    assert "        return w * h\n" in target.read_text(encoding="utf-8")

    # Different relative inner indent (2 spaces instead of 4) MUST NOT match
    with pytest.raises(PatchMatchError) as exc_info:
        patcher.apply_edits(
            [
                SearchReplaceBlock(
                    file_path="nested.py",
                    action="edit",
                    search="def area(self, w: int, h: int) -> int:\n  return w * h",
                    replace="def area(self, w: int, h: int) -> int:\n    return 0",
                )
            ],
            persist_snapshots=False,
        )
    assert "Closest regions:" in str(exc_info.value)
    assert "L" in str(exc_info.value)

    # Uniform `L\d+: ` prefix fallback
    tx2 = patcher.apply_edits(
        [
            SearchReplaceBlock(
                file_path="nested.py",
                action="edit",
                search=(
                    "L2:     def area(self, w: int, h: int) -> int:\n"
                    "L3:         return w * h"
                ),
                replace=(
                    "L2:     def area(self, w: int, h: int) -> int:\n"
                    "L3:         return max(0, w * h)"
                ),
            )
        ],
        persist_snapshots=False,
    )
    assert "return max(0, w * h)" in target.read_text(encoding="utf-8")
    assert tx2.result.modified_files == ["nested.py"]


def test_patcher_rejects_ambiguous_matches(tmp_path: Path) -> None:
    """Ambiguous exact or dedent matches raise AmbiguousMatchError without modifying files."""
    dup = tmp_path / "dup.py"
    original = "def a():\n    return 1\n\ndef b():\n    return 1\n"
    dup.write_text(original, encoding="utf-8")

    patcher = SafePatcher(tmp_path)
    with pytest.raises(AmbiguousMatchError):
        patcher.apply_edits(
            [
                SearchReplaceBlock(
                    file_path="dup.py",
                    action="edit",
                    search="    return 1",
                    replace="    return 2",
                )
            ],
            persist_snapshots=False,
        )
    assert dup.read_text(encoding="utf-8") == original

    # Fuzzy ambiguity (0-indented search matching two 4-indented blocks)
    with pytest.raises(AmbiguousMatchError):
        patcher.apply_edits(
            [
                SearchReplaceBlock(
                    file_path="dup.py",
                    action="edit",
                    search="return 1",
                    replace="return 3",
                )
            ],
            persist_snapshots=False,
        )
    assert dup.read_text(encoding="utf-8") == original


def test_patcher_atomic_rollback_and_transaction_rollback(tmp_path: Path) -> None:
    """Batch failure rolls back edits, restores deleted files, and deletes newly created files."""
    edit_target = tmp_path / "keep.py"
    edit_target.write_text("x = 1\n", encoding="utf-8")
    delete_target = tmp_path / "remove_me.py"
    delete_target.write_text("old = True\n", encoding="utf-8")
    bad_utf8 = tmp_path / "binary.dat"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")

    patcher = SafePatcher(tmp_path)

    # Failure mid-batch (non-UTF8 file) rolls back create, delete, and edit atomically
    with pytest.raises(PatchEncodingError):
        patcher.apply_edits(
            [
                SearchReplaceBlock(
                    file_path="new_dir/created.py",
                    action="create",
                    replace="new = 1\n",
                ),
                SearchReplaceBlock(
                    file_path="remove_me.py",
                    action="delete",
                ),
                SearchReplaceBlock(
                    file_path="keep.py",
                    action="edit",
                    search="x = 1",
                    replace="x = 2",
                ),
                SearchReplaceBlock(
                    file_path="binary.dat",
                    action="edit",
                    search="abc",
                    replace="def",
                ),
            ],
            persist_snapshots=False,
        )

    assert not (tmp_path / "new_dir" / "created.py").exists()
    assert not (tmp_path / "new_dir").exists()
    assert delete_target.read_text(encoding="utf-8") == "old = True\n"
    assert edit_target.read_text(encoding="utf-8") == "x = 1\n"

    # Explicit post-apply PatchTransaction.rollback() (e.g., verifier gate failed)
    tx = patcher.apply_edits(
        [
            SearchReplaceBlock(
                file_path="new_dir/created.py",
                action="create",
                replace="new = 1\n",
            ),
            SearchReplaceBlock(
                file_path="keep.py",
                action="edit",
                search="x = 1",
                replace="x = 99",
            ),
        ],
        persist_snapshots=False,
    )
    assert edit_target.read_text(encoding="utf-8") == "x = 99\n"
    errors = tx.rollback()
    assert errors == []
    assert tx.rolled_back is True
    assert edit_target.read_text(encoding="utf-8") == "x = 1\n"
    assert not (tmp_path / "new_dir" / "created.py").exists()
    with pytest.raises(PatchError):
        tx.commit()


def test_patcher_latin1_second_file_rolls_back_first_file_byte_for_byte(
    tmp_path: Path,
) -> None:
    """Non-UTF-8 Latin-1 bytes in 2nd file raise PatchError and restore 1st byte-for-byte."""
    first = tmp_path / "first.py"
    first_original = b"\xef\xbb\xbfvalue = 1\r\n"
    first.write_bytes(first_original)

    second = tmp_path / "latin1.py"
    second_original = b"# caf\xe9\nname = 'old'\n"
    second.write_bytes(second_original)

    patcher = SafePatcher(tmp_path)
    with pytest.raises(PatchError):
        patcher.apply_edits(
            [
                SearchReplaceBlock(
                    file_path="first.py",
                    action="edit",
                    search="value = 1",
                    replace="value = 2",
                ),
                SearchReplaceBlock(
                    file_path="latin1.py",
                    action="edit",
                    search="name = 'old'",
                    replace="name = 'new'",
                ),
            ],
            persist_snapshots=False,
        )

    assert first.read_bytes() == first_original
    assert second.read_bytes() == second_original


def test_patcher_rejects_redacted_placeholder_in_replace(tmp_path: Path) -> None:
    """SafePatcher rejects edit/create blocks whose replace text contains '[REDACTED:'."""
    target = tmp_path / "cfg.py"
    original = "API_KEY = 'placeholder'\n"
    target.write_text(original, encoding="utf-8")
    patcher = SafePatcher(tmp_path)

    with pytest.raises(PatchError, match=r"\[REDACTED:"):
        patcher.apply_edits(
            [
                SearchReplaceBlock(
                    file_path="cfg.py",
                    action="edit",
                    search="API_KEY = 'placeholder'",
                    replace="API_KEY = '[REDACTED:openai_key]'",
                )
            ],
            persist_snapshots=False,
        )
    assert target.read_text(encoding="utf-8") == original

    with pytest.raises(PatchError, match=r"\[REDACTED:"):
        patcher.apply_edits(
            [
                SearchReplaceBlock(
                    file_path="new_cfg.py",
                    action="create",
                    replace="TOKEN = '[REDACTED:secret]'\n",
                )
            ],
            persist_snapshots=False,
        )
    assert not (tmp_path / "new_cfg.py").exists()


def test_save_and_restore_run_snapshot(tmp_path: Path) -> None:
    """save_run_snapshot + restore_run_snapshot restores modified/deleted and removes created."""
    mod_file = tmp_path / "src" / "mod.py"
    mod_file.parent.mkdir(parents=True)
    orig_bytes = b"\xef\xbb\xbfval = 1\r\n"
    mod_file.write_bytes(orig_bytes)

    del_file = tmp_path / "old.py"
    del_file.write_text("legacy = True\n", encoding="utf-8")

    patcher = SafePatcher(tmp_path, run_id="sub")
    tx1 = patcher.apply_edits(
        [
            SearchReplaceBlock(
                file_path="src/mod.py", action="edit", search="val = 1", replace="val = 2"
            ),
            SearchReplaceBlock(
                file_path="gen/created.py", action="create", replace="created = 1\n"
            ),
        ],
        persist_snapshots=False,
    )
    tx1.commit()
    tx2 = patcher.apply_edits(
        [
            SearchReplaceBlock(
                file_path="src/mod.py", action="edit", search="val = 2", replace="val = 3"
            ),
            SearchReplaceBlock(file_path="old.py", action="delete"),
        ],
        persist_snapshots=False,
    )
    tx2.commit()

    snap_dir = save_run_snapshot(tmp_path, "run-snap1", [tx1, tx2])
    assert snap_dir is not None and (snap_dir / "manifest.json").is_file()
    assert mod_file.read_bytes() == b"\xef\xbb\xbfval = 3\r\n"
    assert not del_file.exists()
    assert (tmp_path / "gen" / "created.py").is_file()

    rb = restore_run_snapshot(tmp_path, "run-snap1")
    assert rb.errors == []
    assert mod_file.read_bytes() == orig_bytes
    assert del_file.read_text(encoding="utf-8") == "legacy = True\n"
    assert not (tmp_path / "gen" / "created.py").exists()
    assert not (tmp_path / "gen").exists()

    with pytest.raises(FileNotFoundError):
        restore_run_snapshot(tmp_path, "missing-run")
    with pytest.raises(PathContainmentError):
        restore_run_snapshot(tmp_path, "../escape")

    # Post-run safety hash check refuses without --force, leaving all files untouched
    import json

    other_file = tmp_path / "src" / "other.py"
    other_file.write_text("k = 1\n", encoding="utf-8")
    mod_file.write_bytes(orig_bytes)
    tx_guard = patcher.apply_edits(
        [
            SearchReplaceBlock(
                file_path="src/mod.py", action="edit", search="val = 1", replace="val = 10"
            ),
            SearchReplaceBlock(
                file_path="src/other.py", action="edit", search="k = 1", replace="k = 2"
            ),
        ],
        persist_snapshots=False,
    )
    tx_guard.commit()
    guard_dir = save_run_snapshot(tmp_path, "run-guard", [tx_guard])
    assert guard_dir is not None
    manifest = json.loads((guard_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "src/mod.py" in manifest["post_run_hashes"]
    assert "src/other.py" in manifest["post_run_hashes"]

    # Simulate user edit to src/mod.py after the run
    mod_file.write_text("val = 999  # user edit\n", encoding="utf-8")
    with pytest.raises(PatchError, match="src/mod.py"):
        restore_run_snapshot(tmp_path, "run-guard", force=False)
    # Neither file was touched when refused
    assert mod_file.read_text(encoding="utf-8") == "val = 999  # user edit\n"
    assert other_file.read_text(encoding="utf-8") == "k = 2\n"

    rb_forced = restore_run_snapshot(tmp_path, "run-guard", force=True)
    assert rb_forced.errors == []
    assert mod_file.read_bytes() == orig_bytes
    assert other_file.read_text(encoding="utf-8") == "k = 1\n"
