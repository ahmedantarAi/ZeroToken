"""3-Tier Adaptive Complexity Gate for routing tasks to Tier 1, 2, or 3."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath

from zerotoken.context.skeleton import RepoSkeleton, collect_repo_files
from zerotoken.schemas import ComplexityDecision, ComplexityTier

_STRONG_TIER3_RE = re.compile(
    r"\b(?:architect|architecture|new\s+subsystem|redesign|concurrency|distributed|"
    r"database\s+schema|migration|migrate)\b",
    flags=re.IGNORECASE,
)
_WEAK_TIER3_RE = re.compile(
    r"\b(?:security|auth|authentication|authorization|schema|async)\b",
    flags=re.IGNORECASE,
)
_STRONG_TIER1_RE = re.compile(
    r"\b(?:rename|docstring|docstrings|type\s+hint|type\s+hints|type\s+annotation|"
    r"typo|single\s+test|unit\s+test|fix\s+bug|comment|comments|simple|helper)\b",
    flags=re.IGNORECASE,
)
_TIER2_RE = re.compile(
    r"\b(?:add\s+endpoint|refactor|implement|integrate|feature|endpoint)\b",
    flags=re.IGNORECASE,
)

_PATH_TOKEN_RE = re.compile(
    r"[A-Za-z0-9_.\-/\\]+/[A-Za-z0-9_.\-/\\]+|[A-Za-z0-9_.\-\\]+\\[A-Za-z0-9_.\-\\]+"
)
_BARE_FILE_RE = re.compile(r"\b([A-Za-z0-9_.\-]+\.[A-Za-z0-9]{1,8})\b")
_SKELETON_SECTION_RE = re.compile(r"^##\s+(.+?)\s*$")
_SKELETON_SYMBOL_RE = re.compile(r"^\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
_TASK_WORD_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\b")


def _extract_skeleton_symbols(skeleton: RepoSkeleton) -> dict[str, set[str]]:
    """Map symbol names in a RepoSkeleton to the files defining them."""
    symbol_to_files: dict[str, set[str]] = defaultdict(set)
    current_file: str | None = None
    for line in skeleton.rendered.splitlines():
        sec = _SKELETON_SECTION_RE.match(line)
        if sec:
            current_file = sec.group(1).strip().replace("\\", "/")
            continue
        if current_file is None:
            continue
        sym = _SKELETON_SYMBOL_RE.match(line)
        if sym:
            symbol_to_files[sym.group(1)].add(current_file)
    return symbol_to_files


def extract_candidate_files(
    task: str,
    repo_files: list[str],
    skeleton: RepoSkeleton | None = None,
) -> list[str]:
    """Identify unambiguous candidate files from explicit paths, filenames, or symbols."""
    normalized_files = [p.replace("\\", "/") for p in repo_files]
    normcase_map = {os.path.normcase(p): p for p in normalized_files}

    matched: list[str] = []
    seen: set[str] = set()

    # 1. Explicit relative path mentions
    for raw_tok in _PATH_TOKEN_RE.findall(task):
        cleaned = raw_tok.strip("`'\".,:;()[]{}").replace("\\", "/").lstrip("./")
        canonical = normcase_map.get(os.path.normcase(cleaned))
        if canonical and canonical not in seen:
            seen.add(canonical)
            matched.append(canonical)

    # 2. Bare filename mentions (only when unambiguous across the entire repo)
    by_basename: dict[str, list[str]] = defaultdict(list)
    for rel in normalized_files:
        by_basename[os.path.normcase(PurePosixPath(rel).name)].append(rel)

    for raw_name in _BARE_FILE_RE.findall(task):
        name_key = os.path.normcase(raw_name)
        hits = by_basename.get(name_key, [])
        if len(hits) == 1 and hits[0] not in seen:
            seen.add(hits[0])
            matched.append(hits[0])

    # 3. Skeleton symbol name search (only when no explicit files matched yet)
    if not matched and skeleton is not None:
        symbol_map = _extract_skeleton_symbols(skeleton)
        task_words = set(_TASK_WORD_RE.findall(task))
        symbol_hits: list[str] = []
        for word in sorted(task_words):
            files = sorted(symbol_map.get(word, set()))
            if len(files) == 1 and files[0] not in seen:
                seen.add(files[0])
                symbol_hits.append(files[0])
        matched.extend(symbol_hits)

    return matched


def _parse_tier_override(tier_override: str | ComplexityTier) -> ComplexityTier | None:
    if isinstance(tier_override, ComplexityTier):
        return tier_override
    normalized = tier_override.strip().lower()
    if normalized == "auto":
        return None
    if normalized == "1":
        return ComplexityTier.LOCAL_ONLY
    if normalized == "2":
        return ComplexityTier.SINGLE_CLI_HYBRID
    if normalized == "3":
        return ComplexityTier.DUAL_CLI_COUNCIL
    raise ValueError(
        f"Invalid tier override {tier_override!r}; expected 'auto', '1', '2', or '3'."
    )


def classify_complexity(
    task: str,
    repo_root: Path | None = None,
    skeleton: RepoSkeleton | None = None,
    repo_files: list[str] | None = None,
    tier_override: str | ComplexityTier = "auto",
) -> ComplexityDecision:
    """Classify task complexity into Tier 1 (local), Tier 2 (hybrid), or Tier 3 (council)."""
    override_tier = _parse_tier_override(tier_override)
    effective_files = (
        repo_files
        if repo_files is not None
        else (
            collect_repo_files(repo_root)
            if repo_root is not None
            else (skeleton.included_files if skeleton is not None else [])
        )
    )
    candidates = extract_candidate_files(task, effective_files, skeleton=skeleton)

    if override_tier is not None:
        return ComplexityDecision(
            tier=override_tier,
            confidence=1.0,
            rationale=f"Explicit --tier {int(override_tier)} override.",
            candidate_files=candidates,
        )

    strong_t3 = [m.group(0) for m in _STRONG_TIER3_RE.finditer(task)]
    weak_t3 = [m.group(0) for m in _WEAK_TIER3_RE.finditer(task)]
    strong_t1 = [m.group(0) for m in _STRONG_TIER1_RE.finditer(task)]
    tier2_hits = [m.group(0) for m in _TIER2_RE.finditer(task)]

    # 1. Strong Tier-3 architectural signal or broad multi-file scope (>= 6 files)
    if strong_t3 or len(candidates) >= 6:
        reasons: list[str] = []
        if strong_t3:
            reasons.append(f"strong Tier-3 keywords ({', '.join(strong_t3[:3])})")
        if len(candidates) >= 6:
            reasons.append(f"{len(candidates)} candidate files")
        return ComplexityDecision(
            tier=ComplexityTier.DUAL_CLI_COUNCIL,
            confidence=0.9,
            rationale="Routed to Tier 3 due to " + " and ".join(reasons) + ".",
            candidate_files=candidates,
        )

    # 2. Strong Tier-1 localized signal with <= 2 files beats weak Tier-3 keywords
    if strong_t1 and len(candidates) <= 2:
        return ComplexityDecision(
            tier=ComplexityTier.LOCAL_ONLY,
            confidence=0.88,
            rationale=(
                f"Routed to Tier 1 due to localized Tier-1 keywords ({', '.join(strong_t1[:3])}) "
                f"with {len(candidates)} candidate file(s)."
            ),
            candidate_files=candidates,
        )

    # 3. Weak Tier-3 signal (without overriding Tier-1 signal)
    if weak_t3:
        return ComplexityDecision(
            tier=ComplexityTier.DUAL_CLI_COUNCIL,
            confidence=0.75,
            rationale=f"Routed to Tier 3 due to sensitive keywords ({', '.join(weak_t3[:3])}).",
            candidate_files=candidates,
        )

    # 4. Explicit Tier-2 signal or medium file count (3..5)
    if tier2_hits or 3 <= len(candidates) <= 5:
        reasons_t2: list[str] = []
        if tier2_hits:
            reasons_t2.append(f"Tier-2 keywords ({', '.join(tier2_hits[:3])})")
        if 3 <= len(candidates) <= 5:
            reasons_t2.append(f"{len(candidates)} candidate files")
        return ComplexityDecision(
            tier=ComplexityTier.SINGLE_CLI_HYBRID,
            confidence=0.8,
            rationale="Routed to Tier 2 due to " + " and ".join(reasons_t2) + ".",
            candidate_files=candidates,
        )

    # 5. Localized 1-2 file task without complex keywords -> Tier 1
    if 1 <= len(candidates) <= 2:
        return ComplexityDecision(
            tier=ComplexityTier.LOCAL_ONLY,
            confidence=0.78,
            rationale=f"Routed to Tier 1 targeting {len(candidates)} localized file(s).",
            candidate_files=candidates,
        )

    return ComplexityDecision(
        tier=ComplexityTier.SINGLE_CLI_HYBRID,
        confidence=0.65,
        rationale="Routed to Tier 2 (no localized file targets or Tier-1 keywords detected).",
        candidate_files=candidates,
    )
