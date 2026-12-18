"""Offline unit tests for 3-Tier Complexity Gate (`router/complexity.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from zerotoken.context.skeleton import RepoSkeleton, build_repo_skeleton
from zerotoken.router.complexity import classify_complexity, extract_candidate_files
from zerotoken.schemas import ComplexityTier


def test_complexity_overrides_and_invalid_tier() -> None:
    """Explicit --tier overrides route deterministically and invalid tiers raise ValueError."""
    d1 = classify_complexity("architect new subsystem", repo_files=[], tier_override="1")
    assert d1.tier == ComplexityTier.LOCAL_ONLY
    assert d1.confidence == 1.0

    d2 = classify_complexity("fix typo", repo_files=[], tier_override="2")
    assert d2.tier == ComplexityTier.SINGLE_CLI_HYBRID

    d3 = classify_complexity("fix typo", repo_files=[], tier_override="3")
    assert d3.tier == ComplexityTier.DUAL_CLI_COUNCIL

    with pytest.raises(ValueError, match="Invalid tier override"):
        classify_complexity("anything", repo_files=[], tier_override="4")


def test_candidate_extraction_all_files_ambiguous_names_and_symbols(tmp_path: Path) -> None:
    """Matches full repo files, skips ambiguous basenames, and falls back to skeleton symbols."""
    (tmp_path / "src" / "a").mkdir(parents=True)
    (tmp_path / "src" / "b").mkdir(parents=True)
    (tmp_path / "src" / "a" / "utils.py").write_text(
        "def alpha_helper():\n    pass\n", encoding="utf-8"
    )
    (tmp_path / "src" / "b" / "utils.py").write_text(
        "def beta_helper():\n    pass\n", encoding="utf-8"
    )
    (tmp_path / "src" / "billing.py").write_text(
        "def compute_invoice_total(amount: float) -> float:\n    return amount\n",
        encoding="utf-8",
    )

    # Ambiguous bare filename "utils.py" matches two files -> NOT blindly picked
    ambig = extract_candidate_files(
        "fix utils.py bug",
        repo_files=["src/a/utils.py", "src/b/utils.py", "src/billing.py"],
    )
    assert ambig == []

    # Explicit relative path matches unambiguously
    explicit = extract_candidate_files(
        "fix src\\a\\utils.py bug",
        repo_files=["src/a/utils.py", "src/b/utils.py"],
    )
    assert explicit == ["src/a/utils.py"]

    # Matches across ALL repo files even when skeleton was truncated
    truncated_skeleton = RepoSkeleton(rendered="# Repository Skeleton\n", included_files=[])
    dec = classify_complexity(
        "add docstring to billing.py",
        repo_root=tmp_path,
        skeleton=truncated_skeleton,
    )
    assert dec.candidate_files == ["src/billing.py"]
    assert dec.tier == ComplexityTier.LOCAL_ONLY

    # Symbol search in skeleton when no filenames are mentioned
    full_skel = build_repo_skeleton(tmp_path, recent_files=set())
    sym_dec = classify_complexity(
        "fix bug in compute_invoice_total",
        repo_root=tmp_path,
        skeleton=full_skel,
    )
    assert sym_dec.candidate_files == ["src/billing.py"]
    assert sym_dec.tier == ComplexityTier.LOCAL_ONLY


def test_whole_word_matching_and_tier1_precedence_over_weak_tier3() -> None:
    """Whole-word matching prevents substring false positives and Tier-1 beats weak Tier-3."""
    # "author" MUST NOT trigger "auth" Tier-3 keyword
    author_dec = classify_complexity(
        "update author field in models.py",
        repo_files=["models.py"],
    )
    assert author_dec.tier == ComplexityTier.LOCAL_ONLY

    # Strong Tier-1 keyword with <= 2 files beats weak Tier-3 keyword ("auth")
    weak_t3_dec = classify_complexity(
        "fix typo in auth docstring inside auth.py",
        repo_files=["auth.py"],
    )
    assert weak_t3_dec.tier == ComplexityTier.LOCAL_ONLY

    # Strong Tier-3 keyword ("architect" / "migration") still routes to Tier 3
    strong_t3_dec = classify_complexity(
        "architect database migration for auth.py",
        repo_files=["auth.py"],
    )
    assert strong_t3_dec.tier == ComplexityTier.DUAL_CLI_COUNCIL

    # Medium task routes to Tier 2
    t2_dec = classify_complexity(
        "refactor billing and add endpoint across modules",
        repo_files=["a.py", "b.py", "c.py"],
    )
    assert t2_dec.tier == ComplexityTier.SINGLE_CLI_HYBRID
