"""Offline unit tests for Surgical File Slicer (`context/slicer.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from zerotoken.context.slicer import build_context_slice
from zerotoken.local.patcher import PathContainmentError
from zerotoken.schemas import CapabilityTag, SubTask


def test_slicer_includes_targets_local_import_signatures_and_tests(tmp_path: Path) -> None:
    """Slicer includes line-numbered targets, AST import signatures, and related tests."""
    pkg = tmp_path / "src" / "myapp"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "helpers.py").write_text(
        "def compute_tax(amount: float) -> float:\n"
        "    secret_rate = 0.2\n"
        "    return amount * secret_rate\n",
        encoding="utf-8",
    )
    (pkg / "billing.py").write_text(
        "from myapp.helpers import compute_tax\n\n"
        "def total_price(subtotal: float) -> float:\n"
        "    return subtotal + compute_tax(subtotal)\n",
        encoding="utf-8",
    )
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_billing.py").write_text(
        "def test_total_price():\n    assert True\n",
        encoding="utf-8",
    )

    subtask = SubTask(
        id="t1",
        title="Update total_price",
        target_files=["src/myapp/billing.py", "src/myapp/new_invoice.py"],
        capability=CapabilityTag.CODING,
        instructions="Adjust total_price rounding",
        acceptance_criteria=["Rounds to 2 decimals"],
        verification_cmd="pytest -q",
    )

    ctx = build_context_slice(tmp_path, subtask, max_tokens=4000)
    assert ctx.subtask_id == "t1"
    assert ctx.target_files == ["src/myapp/billing.py", "src/myapp/new_invoice.py"]
    assert ctx.imported_signature_files == ["src/myapp/helpers.py"]
    assert ctx.test_files == ["tests/test_billing.py"]
    assert ctx.truncated is False
    assert ctx.estimated_tokens <= 4000

    assert "L3: def total_price(subtotal: float) -> float:" in ctx.rendered
    assert "[NEW FILE" in ctx.rendered
    assert "def compute_tax(amount: float) -> float:" in ctx.rendered
    assert "secret_rate" not in ctx.rendered  # body omitted for imported module
    assert "def test_total_price():" in ctx.rendered


def test_slicer_windows_oversized_target_file_with_truncated_flag(tmp_path: Path) -> None:
    """Oversized target files are windowed around matching keywords/symbols with truncated=True."""
    lines = [f"# filler line {i}" for i in range(1, 200)]
    lines[120] = "def calculate_discount(price: float) -> float:"
    lines[121] = "    return price * 0.9"
    (tmp_path / "huge.py").write_text("\n".join(lines) + "\n", encoding="utf-8")

    subtask = SubTask(
        id="t2",
        title="Fix calculate_discount",
        target_files=["huge.py"],
        capability=CapabilityTag.CODING,
        instructions="Fix calculate_discount calculation",
    )

    ctx = build_context_slice(tmp_path, subtask, max_tokens=300)
    assert ctx.truncated is True
    assert ctx.estimated_tokens <= 300
    assert "calculate_discount" in ctx.rendered
    assert "truncated lines" in ctx.rendered


def test_slicer_enforces_path_containment(tmp_path: Path) -> None:
    """Slicer rejects out-of-repo target_files via resolve_safe_repo_path."""
    subtask = SubTask(
        id="bad",
        title="Escape",
        target_files=["../secrets.py"],
        capability=CapabilityTag.CODING,
        instructions="Nope",
    )
    with pytest.raises(PathContainmentError):
        build_context_slice(tmp_path, subtask)


def test_slicer_excludes_secret_files(tmp_path: Path) -> None:
    """build_context_slice never reads or leaks .env, .pem, .key, or id_rsa* files."""
    (tmp_path / "app.py").write_text("def run() -> int:\n    return 1\n", encoding="utf-8")
    for secret_name in (".env", ".env.prod", "cert.pem", "private.key", "id_rsa"):
        (tmp_path / secret_name).write_text(
            f"SUPER_SECRET_{secret_name}=do_not_leak\n", encoding="utf-8"
        )

    subtask = SubTask(
        id="sec",
        title="Inspect app",
        target_files=["app.py", ".env", ".env.prod", "cert.pem", "private.key", "id_rsa"],
        capability=CapabilityTag.CODING,
        instructions="Update app.py only",
    )
    ctx = build_context_slice(tmp_path, subtask, max_tokens=4000)
    assert ctx.target_files == ["app.py"]
    assert "do_not_leak" not in ctx.rendered
    assert "EXCLUDED SECRET FILE" in ctx.rendered
