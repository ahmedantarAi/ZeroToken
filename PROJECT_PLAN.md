# ZeroToken — Zero-API, Local-First Hybrid Coding Orchestrator

> **Tagline:** *Cut Cloud Tokens by 70%+ — Near-Zero Cloud Cost, Full Frontier Planning.*  
> **Document Purpose:** Complete architectural blueprint and implementation specification designed for **Antigravity IDE (AGY) Plan Mode**. All modules, data contracts, constraints, edge cases, and milestone acceptance criteria are specified below so implementation can proceed systematically with minimal ambiguity.

---

## 1. Executive Summary & Core Thesis

**ZeroToken** (CLI: `zerotoken` / short alias `zt`) is a **Zero-API, Local-First 3-Tier Hybrid Agentic Coding Orchestrator** built in Python for individual developers and AI engineers.

### The Problem
1. **API Cost Explosion:** Reasoning and agentic coding workflows consume orders of magnitude more tokens (long chains of thought, multi-step retries, large repo contexts), making cloud APIs prohibitively expensive for everyday development.
2. **Small Local Model (SLM) Ceiling:** Local models running on consumer hardware (8–24 GB RAM/VRAM via Ollama) are fast and free, but struggle with repo-scale planning, noisy contexts, and multi-step tool-calling loops.
3. **Naive Hybrid Failure Modes:** Simply pairing a cloud model with a local model often *increases* cost/latency if the cloud model reads the entire repo, reviews every trivial step, or enters unbounded text-only debates with a weaker local model.

### The Solution
ZeroToken combines four proven engineering mechanisms into one cohesive CLI tool:
1. **3-Tier Adaptive Complexity Routing:** Simple tasks run 100% locally (0% cloud). Medium tasks use a single Supervisor CLI to plan and local models to execute. Complex architectural tasks trigger a **Bounded Dual-CLI Adversarial Debate** before a single line of code is written.
2. **BYO-CLI (Bring Your Own CLI) Zero-API Layer:** Orchestrates locally installed CLI agents (starting with **Gemini CLI**, pluggable for **Claude Code** and **Codex CLI**) via Windows-safe subprocess adapters—requiring **$0 in API keys**. Supports both **Cross-Model Debate** (2 different CLIs) and **Single-CLI Adversarial Mode** (1 CLI called in isolated stateless sessions with opposing Architect/Critic personas).
3. **Capability-Based Local Specialist Routing + VRAM-Aware Batching:** Dynamically inspects installed Ollama models, routes each subtask to the best local specialist (coding, reasoning, tests, docs), and schedules subtasks in model-grouped batches to prevent VRAM thrashing.
4. **Deterministic Verification Gate + Evidence-Based Review:** Local syntax checks, linters, and unit tests run *before* any cloud review. Local models self-repair deterministic failures offline. Any final cloud review or disagreement requires **objective evidence** (file lines, diffs, or test traces) and is strictly capped at **2 rounds**.

### North-Star Quantitative Goal
Achieve **>= 85–90% of Frontier-CLI-only task pass rate** while reducing **cloud CLI token/call consumption by >= 70%** on a reproducible 15–20 task local coding benchmark, while logging clean verified trajectories for future **QLoRA/Unsloth fine-tuning** (Phase 2).

---

## 2. Target Environment & Technology Stack

- **Primary OS:** Windows 10/11 (PowerShell / CMD), with full cross-platform compatibility for Linux/macOS.
  - *Critical Windows Constraint:* All subprocess CLI invocations MUST pass large prompts via `stdin` (UTF-8) rather than command-line arguments to avoid Windows' 8,191-character command-line limit and shell-escaping bugs.
- **Language:** Python 3.11+ (`pyproject.toml`, `src/` layout).
- **Core Dependencies:**
  - `pydantic>=2.7` & `pydantic-settings`: Strict JSON schemas for plans, critiques, edits, reviews, and configs.
  - `typer>=0.12` & `rich>=13.7`: CLI commands (`zerotoken` and short alias `zt`), live progress tables, diff rendering, savings summary panels.
  - `httpx>=0.27`: Async HTTP client for Ollama REST API (`http://localhost:11434`).
  - `pyyaml>=6.0`: User configuration (`zerotoken.yaml`).
  - `tree-sitter` + `tree-sitter-language-pack` (optional/graceful fallback to Python `ast` + regex for non-Python files): Repo Skeleton & AST context slicing.
  - `aiosqlite` / `sqlite3`: Local telemetry, benchmark results, and trajectory storage.
- **Dev / Verification Dependencies:** `pytest`, `pytest-asyncio`, `ruff`, `mypy`.
- **External Runtimes:**
  - **Local:** Ollama (required for local execution; extensible to `llama.cpp` server).
  - **Supervisor CLI:** Gemini CLI (default adapter), plus pluggable adapters for Claude Code / Codex CLI.

---

## 3. System Architecture & End-to-End Execution Pipeline

```text
User Task + Target Repo
        │
        ▼
[1. Context Compiler] ──► Generates Compressed Repo Skeleton (AST/Symbols, <= 3,500 tokens)
        │
        ▼
[2. Complexity Gate]  ──► Classifies Task:
        │
        ├── TIER 1 (Simple)  ───────────────────────────► [4. Local Specialist Router]
        │                                                       (0% Cloud Usage)
        ├── TIER 2 (Medium)  ──► [3a. Single-CLI Planner] ──► [4. Local Specialist Router]
        │
        └── TIER 3 (Complex) ──► [3b. Adversarial Council] ──► [4. Local Specialist Router]
                                 (Architect <-> Critic,
                                  Max 2 Rounds, JSON Plan)
                                                                      │
                                                                      ▼
                                                       [5. VRAM-Aware Batch Executor]
                                                       (Applies Search/Replace Patches)
                                                                      │
                                                                      ▼
                                                       [6. Deterministic Gate (FREE)]
                                                       (AST/Syntax + Linter + Pytest)
                                                                      │
                                                         ┌────────────┴────────────┐
                                                       FAIL                       PASS
                                                         │                         │
                                                         ▼                         ▼
                                            Local Self-Repair Loop       [7. Evidence-Based Review]
                                            (Up to N=3 local retries)    (Compact Git Diff + Test Log)
                                                         │               (Optional Tier 2 / On Tier 3)
                                                  Still Failing?                   │
                                                         │                 ┌───────┴───────┐
                                                         ▼               APPROVED       ISSUES
                                            Compact Escalation Bundle      │               │
                                            ──► Supervisor CLI Diagnosis   ▼               ▼
                                            ──► Local Applies Fix      [8. Commit/    Local Verifies
                                                                        Telemetry &   w/ Evidence
                                                                        Trajectory    (Max 2 Rounds)
                                                                        JSONL Log]
```

---

## 4. Detailed Subsystem Specifications

### 4.1 Context Compiler (`src/zerotoken/context/`)
Small local models degrade rapidly with noisy context, and Supervisor CLIs waste quota on raw file dumps.
- **Repo Skeleton Builder (`skeleton.py`):**
  - Respects `.gitignore` and skips binary/vendor/venv/node_modules directories.
  - For Python files: uses `ast` to extract module docstrings, imports, class names, method/function signatures (with type hints), and line numbers — **omitting function bodies**.
  - For JS/TS/other files: uses `tree-sitter` (if installed) or lightweight regex signature extraction.
  - Hard token budget cap (default: `3,500` tokens estimated via `chars / 4`), prioritizing files matching keywords in the user prompt or recently modified in `git status`/`git log`.
- **Surgical File Slicer (`slicer.py`):**
  - For each local subtask, builds a minimal prompt bundle containing ONLY:
    1. Full content of the exact target file(s) (with line numbers).
    2. Signatures (not bodies) of directly imported local symbols.
    3. Relevant test file snippet (if modifying tested code).
    4. Exact subtask instructions & acceptance criteria from the `ExecutionPlan`.

### 4.2 3-Tier Complexity Gate (`src/zerotoken/router/complexity.py`)
Determines the cheapest tier capable of solving the task reliably:
- **Heuristic Signals + Optional Fast Local Classifier:**
  - Count of likely affected files (from prompt mentions / symbol search).
  - Task keywords (`rename`, `docstring`, `type hint`, `single test` -> Tier 1; `add endpoint`, `refactor module` -> Tier 2; `architect`, `migrate`, `concurrency`, `new subsystem`, `security` -> Tier 3).
  - User override flag on CLI: `--tier 1|2|3|auto` (default `auto`).
- **Output:** `ComplexityDecision(tier=1|2|3, confidence=float, rationale=str, estimated_files=list[str])`.

### 4.3 BYO-CLI Adapter Layer (`src/zerotoken/cli_adapters/`)
Abstracts all external CLI agents behind a strict, Windows-safe interface:
- **`BaseCLIAdapter` (Abstract Base Class):**
  - `name: str`
  - `async def is_available() -> bool` (checks `shutil.which` + lightweight `--version` check)
  - `async def invoke(system_prompt: str, user_prompt: str, response_model: type[BaseModel], timeout_sec: int = 120) -> tuple[BaseModel, CLICallMetrics]`
- **Reliability & Parsing Rules:**
  1. Combine system + user prompt into a clean delimited payload piped via **`stdin`** (`encoding="utf-8"`). Never pass long prompts as CLI argv.
  2. Instruct the CLI to return **ONLY valid JSON** matching the injected Pydantic JSON schema.
  3. **Robust JSON Extractor:** Strip markdown code fences (` ```json ... ``` `), locate outermost `{...}` JSON object, validate via `response_model.model_validate_json(...)`.
  4. **Format-Repair Retry:** If JSON validation fails, retry once with the exact Pydantic validation error message before raising `CLIParseError`.
  5. Record exact wall-clock latency and estimated input/output token counts in `CLICallMetrics`.
- **Concrete Adapters:**
  - `GeminiCLIAdapter` (Milestone 4 primary): Invokes `gemini` CLI via configurable command template in `zerotoken.yaml` (e.g., `["gemini", "-p", "-"]` or configured flags, easily adaptable to CLI flag updates without changing Python code).
  - `ClaudeCodeCLIAdapter` & `CodexCLIAdapter`: Configurable command-template adapters using the same base `SubprocessCLIAdapter` class so adding a second CLI requires zero code changes—only a YAML entry.

### 4.4 Supervisor Council & Adversarial Debate Protocol (`src/zerotoken/council/`)
Used on **Tier 2** (Planner only) and **Tier 3** (Full Adversarial Debate):
- **Mode Selection:**
  - **Cross-Model Mode:** If `len(configured_available_clis) >= 2`, `cli[0]` acts as `Architect` and `cli[1]` acts as `Critic`.
  - **Single-CLI Adversarial Mode:** If only 1 CLI is available (e.g., Gemini CLI only), the same CLI is invoked in **two completely independent, stateless subprocess calls**—Call 1 with the `Architect` prompt, Call 2 with a strict `Adversarial Critic` prompt that has zero memory of generating the plan.
- **Debate Protocol (`debate.py`):**
  1. **Step 1 (Proposal):** `Architect` receives `(UserTask, RepoSkeleton, AvailableLocalCapabilities)` -> returns `ExecutionPlan` (ordered DAG of `SubTask`s, each with `id`, `depends_on`, `target_files`, `capability`, `instructions`, `acceptance_criteria`, `verification_cmd`).
  2. **Step 2 (Critique — Tier 3 only):** `Critic` receives `(UserTask, RepoSkeleton, ExecutionPlan)` -> returns `PlanCritique` containing `approved: bool` and `issues: list[CritiqueIssue]` where each issue has `severity` (`blocking` | `warning`), `target_subtask_id`, `evidence_or_risk`, and `suggested_fix`.
  3. **Step 3 (Convergence):**
     - If `approved == True` or zero `blocking` issues -> Lock `ExecutionPlan` immediately (saves a full CLI call!).
     - If `blocking` issues exist -> Send `PlanCritique` to `Architect` to produce revised `ExecutionPlan`.
     - **Hard Cap:** Maximum **2 critique rounds** (default `max_debate_rounds = 1` for speed, configurable up to `2`). Never allow unbounded loops.

### 4.5 Local Model Registry, Capability Router & VRAM-Aware Scheduler (`src/zerotoken/local/`)
- **Dynamic Ollama Discovery (`ollama_client.py` & `registry.py`):**
  - Calls `GET /api/tags` and `POST /api/show` to list installed models, parameter sizes, quantization, and context limits.
  - Matches installed models against a **Capability Profile Map** (with defaults in `zerotoken.yaml`, e.g.: `qwen*` -> `coding`, `deepseek-r1*` -> `reasoning`, `devstral*` -> `coding`, `gemma*` -> `general/docs`, `phi*` -> `fast/tests`).
  - Fallback rule: If only 1 local model is installed, all capabilities gracefully route to it.
- **VRAM-Aware Batch Scheduler (`scheduler.py`):**
  - Takes the `ExecutionPlan` DAG (`depends_on` edges) and performs a **Model-Affinity Topological Sort**:
    - Among all ready-to-run subtasks (whose dependencies are satisfied), always prioritize subtasks assigned to the **currently loaded local model** before switching to a different model.
    - Minimizes Ollama model unload/reload cycles and tracks `vram_swaps` in telemetry.
- **Safe Patch Execution (`patcher.py`):**
  - Local models output structured `FileEdit` operations (`SEARCH` / `REPLACE` blocks with exact context matching, or `CREATE_FILE` for new files) validated via Pydantic.
  - Includes a **Fuzzy/Whitespace-Tolerant Matcher** fallback if indentation differs slightly, plus **Automatic File Backup / Rollback** (in-memory or `.zerotoken/snapshots/`) so failed edits never corrupt the repo.

### 4.6 Deterministic Verification Gate & Self-Repair (`src/zerotoken/verifier/`)
Runs **100% locally and free** after each subtask/batch:
1. **Syntax Gate:** `ast.parse` for Python files (instant failure catch before running heavy tests).
2. **Linter / Type Gate:** Runs `ruff check` / `mypy` (if present in repo or enabled in config).
3. **Test Gate:** Runs `verification_cmd` from the `SubTask` or auto-detected test runner (`pytest -q`, `npm test`, etc.) with strict timeout.
- **Local Self-Repair Loop:**
  - If any gate fails, captures the **trimmed stderr/traceback** (last 60 lines) + exact failing file snippet and sends it back to the Local Specialist Model to fix.
  - Repeats up to `max_local_retries` (default `3`).
- **Evidence-Based Cloud Escalation:**
  - Only if all local retries fail, builds a compact `EscalationBundle` (`subtask`, `git_diff`, `last_error_trace`, `local_attempts_summary`) and asks the Supervisor CLI for a **targeted fix hint or patch**, which is then applied and re-verified locally.

### 4.7 Evidence-Based Final Review & Bounded Debate (`src/zerotoken/review/`)
- Triggered after Deterministic Gate passes (enabled by default on **Tier 3**, optional on **Tier 2**, disabled on **Tier 1**).
- Sends ONLY the compact `git diff` + `VerificationResult` summary + `UserTask` to the Supervisor CLI.
- **Anti-Sycophancy Pushback Protocol:**
  - If Supervisor returns `ReviewIssue(file, line, problem, severity="blocking")`:
    - The Local Model inspects the actual file lines and test outputs in the workspace.
    - **Case A (Confirmed):** Local fixes the code and re-runs the Deterministic Gate.
    - **Case B (Refuted):** Local may reject the critique **ONLY** by returning `EvidenceRebuttal(quoted_code_lines, command_output, explanation)`.
  - **Hard Cap:** Maximum **2 rounds**. If still unresolved, ZeroToken halts cleanly and displays a side-by-side summary of the disagreement for the human developer.

### 4.8 Telemetry, Savings Dashboard & Phase-2 ML Trajectory Logger (`src/zerotoken/telemetry/`)
- **SQLite Database (`.zerotoken/telemetry.db`):**
  - Tables: `runs`, `subtasks`, `cli_calls`, `local_calls`, `verification_events`.
  - Computes real metrics per run:
    - `cloud_calls_count`, `estimated_cloud_tokens`
    - `local_calls_count`, `local_tokens_generated`
    - `estimated_cloud_savings_pct` (comparing actual cloud tokens vs. estimated full-cloud baseline for the same diff/context)
    - `local_first_pass_rate`, `vram_swaps`, `wall_clock_sec`.
- **Distillation Trajectory Exporter (`trajectories.py`):**
  - Whenever a local model fails a subtask and a Supervisor escalation (or later retry) succeeds and passes the Deterministic Gate, writes a clean JSONL record to `.zerotoken/trajectories/verified_fixes.jsonl`:
    ```json
    {"task": "...", "context_slice": "...", "failed_attempt": "...", "error_trace": "...", "verified_solution": "...", "model_used": "..."}
    ```
  - This directly powers **Phase 2 (Auto-QLoRA Fine-Tuning)** with zero extra refactoring.

---

## 5. Repository Directory Structure

```text
F:\New Ai Project\
├── PROJECT_PLAN.md
├── pyproject.toml
├── zerotoken.example.yaml
├── README.md
├── src/
│   └── zerotoken/
│       ├── __init__.py
│       ├── main.py                  # Typer CLI entrypoint (`zerotoken` / `zt`: run, doctor, models, stats, bench)
│       ├── config.py                # Pydantic settings & YAML loader
│       ├── schemas.py               # All Pydantic v2 data contracts
│       ├── orchestrator.py          # Master 3-Tier pipeline controller
│       ├── context/
│       │   ├── __init__.py
│       │   ├── skeleton.py          # AST/Symbol Repo Map generator
│       │   └── slicer.py            # Surgical file & import slicer for SLMs
│       ├── router/
│       │   ├── __init__.py
│       │   └── complexity.py        # 3-Tier Complexity Gate
│       ├── cli_adapters/
│       │   ├── __init__.py
│       │   ├── base.py              # BaseCLIAdapter + Windows-safe stdin subprocess + JSON extractor
│       │   ├── gemini.py            # GeminiCLIAdapter
│       │   └── generic.py           # Configurable template adapter (Claude Code, Codex CLI, etc.)
│       ├── council/
│       │   ├── __init__.py
│       │   ├── prompts.py           # Architect & Adversarial Critic prompt templates
│       │   └── debate.py            # Single-CLI Adversarial & Cross-Model Debate engine
│       ├── local/
│       │   ├── __init__.py
│       │   ├── ollama_client.py     # Async httpx Ollama API client
│       │   ├── registry.py          # Dynamic model discovery & capability matching
│       │   ├── scheduler.py         # VRAM-aware model-affinity topological scheduler
│       │   ├── worker.py            # Local subtask execution & self-repair loop
│       │   └── patcher.py           # Search/Replace patch applier + snapshot rollback
│       ├── verifier/
│       │   ├── __init__.py
│       │   └── gate.py              # Syntax + Linter + Test deterministic gate
│       ├── review/
│       │   ├── __init__.py
│       │   └── evidence_review.py   # Compact diff review + evidence-backed pushback loop
│       └── telemetry/
│           ├── __init__.py
│           ├── db.py                # SQLite metrics persistence
│           ├── trajectories.py      # Verified JSONL trajectory exporter (for Phase 2 QLoRA)
│           └── reporter.py          # Rich terminal dashboard & Markdown summary
├── benchmarks/
│   ├── tasks.yaml                   # 15–20 real Python coding tasks (Tier 1 / 2 / 3)
│   └── runner.py                    # Compares Local-Only vs Frontier-CLI vs ZeroToken
└── tests/
    ├── test_skeleton.py
    ├── test_complexity.py
    ├── test_cli_adapter.py
    ├── test_debate.py
    ├── test_scheduler.py
    ├── test_patcher.py
    ├── test_verifier.py
    └── test_orchestrator_e2e.py     # Full mocked E2E tests for Tier 1, 2, 3
```

---

## 6. Core Pydantic Data Contracts (`src/zerotoken/schemas.py`)

Implement these strict Pydantic v2 models as the backbone of all inter-component communication:

- `ComplexityTier(IntEnum)`: `LOCAL_ONLY = 1`, `SINGLE_CLI_HYBRID = 2`, `DUAL_CLI_COUNCIL = 3`.
- `ComplexityDecision`: `tier: ComplexityTier`, `confidence: float`, `rationale: str`, `candidate_files: list[str]`.
- `CapabilityTag(StrEnum)`: `CODING`, `REASONING`, `TESTS`, `DOCS`, `GENERAL`.
- `SubTask`: `id: str`, `title: str`, `depends_on: list[str]`, `target_files: list[str]`, `capability: CapabilityTag`, `instructions: str`, `acceptance_criteria: list[str]`, `verification_cmd: str | None`.
- `ExecutionPlan`: `summary: str`, `subtasks: list[SubTask]`, `global_verification_cmd: str | None`.
- `CritiqueIssue`: `severity: Literal["blocking", "warning"]`, `target_subtask_id: str | None`, `description: str`, `evidence_or_risk: str`, `suggested_fix: str`.
- `PlanCritique`: `approved: bool`, `issues: list[CritiqueIssue]`, `overall_assessment: str`.
- `SearchReplaceBlock`: `file_path: str`, `action: Literal["edit", "create", "delete"]`, `search: str | None`, `replace: str`.
- `WorkerOutput`: `edits: list[SearchReplaceBlock]`, `notes: str`.
- `VerificationResult`: `passed: bool`, `syntax_ok: bool`, `lint_ok: bool`, `tests_ok: bool`, `error_summary: str`, `raw_output_tail: str`, `duration_sec: float`.
- `ReviewIssue`: `severity: Literal["blocking", "nit"]`, `file_path: str`, `line_hint: str | None`, `problem: str`, `suggested_fix: str`.
- `DiffReview`: `approved: bool`, `issues: list[ReviewIssue]`.
- `EvidenceRebuttal`: `issue_index: int`, `accepted: bool`, `evidence_quote: str`, `explanation: str`.
- `RunSummary`: `run_id: str`, `tier: ComplexityTier`, `passed: bool`, `cloud_calls: int`, `local_calls: int`, `est_cloud_tokens: int`, `local_tokens: int`, `est_cloud_savings_pct: float`, `vram_swaps: int`, `duration_sec: float`.

---

## 7. CLI Commands (`src/zerotoken/main.py`)

Expose a clean Typer CLI with entrypoints `zerotoken` and short alias `zt` in `pyproject.toml`:
1. `zt doctor` / `zerotoken doctor`: Checks Python version, Git availability, Ollama server reachability, installed Ollama models & detected capabilities, and available Supervisor CLIs (e.g., `gemini`). Prints a Rich status table.
2. `zt models`: Lists detected local Ollama models, sizes, and their assigned capability profiles.
3. `zt run "<task>" [--repo .] [--tier auto|1|2|3] [--dry-run] [--no-review]`: Runs the full orchestrator. `--dry-run` stops after planning/debate and prints the `ExecutionPlan` without modifying files.
4. `zt stats [--last 10]`: Displays cumulative runs, pass rates, average cloud savings %, and VRAM swap stats from SQLite.
5. `zt bench [--suite benchmarks/tasks.yaml] [--modes local,hybrid,cloud]`: Runs the reproducible benchmark harness and writes a comparison Markdown report.

---

## 8. Phased Implementation Roadmap (For AGY Plan Mode)

Execute in strict milestone order. Do not advance to the next milestone until all unit tests for the current milestone pass via `pytest`.

### Milestone 1 — Scaffolding, Config & Diagnostics
- Initialize `pyproject.toml` (with `zerotoken` and `zt` console scripts), `src/zerotoken/` package layout, `zerotoken.example.yaml`, and `schemas.py`.
- Implement `config.py` (loads `zerotoken.yaml` with sensible defaults).
- Implement `telemetry/db.py` (SQLite schema initialization).
- Implement `zt doctor` and `zt models` commands.
- **Acceptance Criteria:** `pip install -e ".[dev]"` succeeds; `zt doctor` cleanly reports Ollama & Gemini CLI status on Windows; schema unit tests pass.

### Milestone 2 — Context Compiler, Local Registry, Scheduler & Safe Patcher
- Implement `context/skeleton.py` (AST-based Python skeleton + `.gitignore` filter + token budget cap) and `context/slicer.py`.
- Implement `local/ollama_client.py` (async `/api/tags`, `/api/show`, `/api/chat` with structured JSON format option).
- Implement `local/registry.py` (capability matching + single-model fallback) and `local/scheduler.py` (VRAM-aware topological batching).
- Implement `local/patcher.py` (exact & whitespace-tolerant Search/Replace + automatic snapshot rollback on failure).
- **Acceptance Criteria:** Unit tests verify skeleton compression, VRAM-aware scheduling minimizes swaps on a 5-task DAG, and patcher cleanly rolls back failed multi-file edits.

### Milestone 3 — Complexity Gate, Deterministic Gate & Tier-1 Offline Loop
- Implement `router/complexity.py` (heuristic + `--tier` override).
- Implement `verifier/gate.py` (syntax check + auto-detected `ruff`/`pytest` with timeout and trimmed trace extraction).
- Implement `local/worker.py` (local execution + up to `N=3` self-repair retries).
- Wire Tier 1 end-to-end in `orchestrator.py`.
- **Acceptance Criteria:** `zt run "<simple task>" --tier 1` modifies a sample repo, runs `pytest`, self-repairs a deliberate syntax/test bug, and completes with **0 cloud calls**.

### Milestone 4 — Windows-Safe BYO-CLI Adapters & Adversarial Council Debate
- Implement `cli_adapters/base.py` (UTF-8 `stdin` piping, timeout, markdown fence stripping, Pydantic validation + 1 retry on malformed JSON).
- Implement `cli_adapters/gemini.py` and `cli_adapters/generic.py`.
- Implement `council/prompts.py` and `council/debate.py` supporting both **Cross-Model Mode** and **Single-CLI Adversarial Mode** with strict `max_debate_rounds <= 2`.
- Wire Tier 2 and Tier 3 planning -> local execution in `orchestrator.py`.
- **Acceptance Criteria:** Mocked unit tests verify Single-CLI stateless isolation, early exit when Critic approves on Round 1, hard stop at Round 2, and Windows UTF-8 stdin piping with >10,000-char prompts.

### Milestone 5 — Evidence-Based Review, Escalation & Trajectory Logging
- Implement `review/evidence_review.py` (compact `git diff` review + evidence-backed rebuttal + max 2 rounds + human conflict handoff).
- Implement compact `EscalationBundle` handoff when local retries exhaust.
- Implement `telemetry/trajectories.py` (exports verified fixes to `.zerotoken/trajectories/verified_fixes.jsonl`) and `telemetry/reporter.py` (Rich run summary panel with Cloud Savings %).
- **Acceptance Criteria:** Full mocked E2E tests (`test_orchestrator_e2e.py`) pass for Tier 1, Tier 2, Tier 3, local failure -> cloud escalation, and Critic rebuttal flows.

### Milestone 6 — Reproducible Benchmark Harness & Documentation
- Author `benchmarks/tasks.yaml` with 15 real self-contained Python coding tasks (5 Tier-1, 5 Tier-2, 5 Tier-3) with automated `pytest` suites.
- Implement `benchmarks/runner.py` to run isolated Git copies under 3 modes (`local_only`, `hybrid_council`, `frontier_cli_only`) and output a Markdown + CSV comparison table (Pass@1, Cloud Calls, Est. Cloud Tokens, Cloud Savings %, Wall-Clock Time).
- Write a crisp `README.md` with architecture diagram, setup instructions, and benchmark results template.
- **Acceptance Criteria:** `zt bench` runs cleanly on a subset of tasks and outputs a valid Markdown evaluation report.

---

## 9. Engineering Guardrails & Explicit Non-Goals (For AGY)

1. **Zero Paid API Dependency:** Never require `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY` for core functionality. All supervisor access goes through configurable local CLI commands.
2. **No Full-Repo Dumps:** Never send raw un-sliced repository contents to either the Supervisor CLI or Local SLMs. Always go through `context/skeleton.py` or `context/slicer.py`.
3. **Strict Loop Bounds:** Every retry/debate loop MUST have an explicit hard cap (`max_debate_rounds <= 2`, `max_local_retries <= 3`, `max_review_rounds <= 2`).
4. **Workspace Safety:** Always snapshot target files before editing and support clean rollback; never run `git reset --hard` or destructive Git commands without explicit user confirmation.
5. **Offline-Testable Architecture:** Every unit and E2E test under `tests/` MUST mock Ollama HTTP responses and CLI subprocess calls so `pytest` runs deterministically in < 5 seconds offline.
6. **Out of Scope for v1 (Deferred to Phase 2):** Web UI dashboard, automatic QLoRA training execution (v1 only *logs* clean trajectories for Phase 2), and multi-repo orchestration.
