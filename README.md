# ZeroToken (`zt`)

[![CI](https://github.com/ahmedantarAi/ZeroToken/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmedantarAi/ZeroToken/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Release](https://img.shields.io/github/v/release/ahmedantarAi/ZeroToken?color=065F46)](https://github.com/ahmedantarAi/ZeroToken/releases/tag/v0.1.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Zero-API, Local-First 3-Tier Hybrid Agentic Coding Orchestrator.**  
*Keep frontier planning and adversarial review where they matter — run execution, syntax/lint/test verification, and self-repair locally on Ollama with `$0` in API keys.*

---

## Why ZeroToken?

Sending raw repositories and unbounded retry loops to cloud models burns quota fast, while small local models (`7B–14B`) struggle when handed noisy repo-wide context or complex architectural changes.

**ZeroToken** (`zerotoken` / `zt`) solves both problems by combining four mechanisms:

1. **Adaptive 3-Tier Routing:** Localized fixes run **100% offline** (Tier 1, `0` cloud calls). Multi-file refactors use a single Supervisor CLI to emit a structured DAG plan executed locally (Tier 2). Complex architectural, security, concurrency, or schema changes trigger a bounded **Adversarial Council** before editing (Tier 3).
2. **BYO-CLI Zero-API Layer:** Invokes locally authenticated CLIs (**Gemini CLI**, **Codex CLI**, or configurable generic templates) via Windows-safe UTF-8 `stdin` subprocesses — no `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY` required.
3. **VRAM-Aware Local Batching:** Discovers installed Ollama models, maps capability tags (`coding`, `reasoning`, `tests`, `docs`, `general`), and schedules DAG subtasks by loaded-model affinity to minimize VRAM swaps.
4. **Deterministic Gate Before Cloud Review:** Every edit is applied atomically via `SafePatcher` (with snapshot rollback) and checked locally (`ast.parse` -> blocking `ruff` -> `pytest` / `npm test` with up to 3 self-repair retries) before any optional cloud escalation or evidence-based diff review.

---

## 3-Tier Architecture

```mermaid
flowchart TD
    U["User Task + Target Repo"] --> CC["1. Context Compiler (AST Repo Skeleton <= 3,500 tokens)"]
    CC --> CG["2. Complexity Gate (Tier 1 / 2 / 3 or --tier override)"]

    CG -->|"Tier 1 (Simple / 1-2 files)"| SR["4. Local Specialist Router (0% Cloud)"]
    CG -->|"Tier 2 (Medium)"| SC["3a. Single-CLI Planner (ExecutionPlan DAG)"]
    CG -->|"Tier 3 (Complex)"| AC["3b. Adversarial Council (Architect <-> Critic, <= 2 rounds)"]

    SC --> SR
    AC --> SR

    SR --> VE["5. VRAM-Aware Scheduler + SafePatcher (Atomic Snapshots)"]
    VE --> DG["6. Deterministic Gate (AST + Ruff + Pytest)"]

    DG -->|"FAIL"| LR["Local Self-Repair (<= 3 retries)"]
    LR -->|"Still Failing (Tier 2/3)"| EB["Compact Escalation Bundle -> Supervisor Hint"]
    EB --> VE

    DG -->|"PASS"| ER["7. Evidence-Based Review (Compact Diff, <= 2 rounds, Tier 3 / --review)"]
    ER -->|"Approved / Skipped"| TL["8. SQLite Telemetry + QLoRA Trajectory JSONL"]
    ER -->|"Blocked w/ Evidence"| LR
    ER -->|"Unresolved Conflict"| HC["Halt Cleanly for Human Review (Exit 3)"]
```

---

## Prerequisites & Installation

- **Python:** `3.11+`
- **Git:** on `PATH`
- **Local Runtime:** [Ollama](https://ollama.com) running locally with at least one chat model (e.g. `ollama pull qwen2.5-coder:7b`)
- **Supervisor CLI (optional for Tier 1, required for Tier 2/3 & `hybrid`/`cloud` benchmarks):** locally installed & authenticated `gemini` and/or `codex` CLI

```bash
# Core + dev + local Web UI (`zt ui`) — required for the full test suite
pip install -e ".[dev,ui]"

# Or install only core + dev (without Web UI)
pip install -e ".[dev]"

# Optional/experimental: tree-sitter dependencies (non-Python skeleton extraction currently uses regex fallback)
pip install -e ".[treesitter]"
```

Verify both entrypoints (`zerotoken` and `zt`) are available:

```bash
zt --help
```

---

## Quickstart

### 1. Check Environment & Auth Readiness

```bash
# Fast local check (Python, Git, Ollama daemon/models, Supervisor CLI binaries, storage)
zt doctor

# Deep check: sends one tiny JSON ping per enabled Supervisor CLI (uses small CLI quota)
zt doctor --deep
```

### 2. Inspect Discovered Ollama Models & Capability Profiles

```bash
zt models
```

### 3. Run the Orchestrator on a Task

```bash
# Adaptive 3-tier routing
zt run "Fix bug in src/pricing.py where negative prices are accepted" --repo .

# Force 100% offline execution (0 cloud calls)
zt run "Add docstring and type hints to parse_duration in src/time_parse.py" --tier 1

# Preview the ExecutionPlan DAG without modifying repository files (caches plan)
zt run "Refactor CSV pipeline across loader, validator, and aggregator" --tier 2 --dry-run

# Reuse cached plan on a subsequent run; opt in to Tier 2 diff review
zt run "Refactor CSV pipeline across loader, validator, and aggregator" --reuse-plan --review
```

### 4. Launch the Local Web UI (`zt ui`)

Operate every ZeroToken command from a 100% offline, self-contained local web app (Run Task, History & Rollback with SHA-256 verification, Benchmarks, Telemetry & Stats, Local Models, System Doctor, and Configuration with presets):

```bash
zt ui --repo .
# Opens http://127.0.0.1:8765 automatically (use --no-browser to skip)
```

**Run Task View (Dark Mode)**

![ZeroToken Local Web UI — Run Task view in Dark Mode](docs/assets/ui-run.png)

**Benchmarks View (15-Task Suite & Pre-Run Cloud Estimate)**

![ZeroToken Local Web UI — Benchmarks view with 15-task suite and Tier filter](docs/assets/ui-benchmarks.png)

**Interactive Walkthrough Demo (Dark Mode)**

![ZeroToken Local Web UI — Interactive Walkthrough Demo](docs/assets/demo.gif)

### 5. Roll Back a Run Safely & View Telemetry

```bash
# Restore files from .zerotoken/snapshots/<run_id>/ (refuses to overwrite post-run manual edits without --force)
zt rollback <run_id>

# View cumulative telemetry & export Markdown
zt stats --last 15 --markdown .zerotoken/stats.md
```

### 6. Run the Reproducible Benchmark Harness

```bash
# Compare Local-Only, Hybrid (3-Tier), and Frontier Cloud CLI baseline on all 15 tasks
zt bench --suite benchmarks/tasks.yaml --modes local,hybrid,cloud --output .zerotoken/benchmarks/

# Run a quick subset of tasks
zt bench --modes local,hybrid --tasks t1_bugfix_discount,t2_refactor_csv_pipeline --limit 2

# Resume an interrupted benchmark run from its incremental CSV
zt bench --resume .zerotoken/benchmarks/benchmark_<run_id>.csv
```

---

## Configuration (`zerotoken.yaml`)

Copy [`zerotoken.example.yaml`](zerotoken.example.yaml) to `zerotoken.yaml` in your repository root (or pass `--config <path>`).  
Precedence: `ZEROTOKEN_*` environment variables (with `__` nesting, e.g. `ZEROTOKEN_OLLAMA__BASE_URL`) > `zerotoken.yaml` > built-in defaults.

Key verified settings from [`zerotoken.example.yaml`](zerotoken.example.yaml):

- **Ollama:** `base_url: "http://localhost:11434"`, `default_num_ctx: 8192`, `max_num_ctx: 32768`, `output_headroom_tokens: 2048`.
- **Capability Profiles:** Glob matching (`qwen*` -> `coding`, `deepseek-r1*` -> `reasoning`, `devstral*` -> `coding`, `gemma*` -> `docs`/`general`, `phi*` -> `tests`/`general`). Automatically falls back to your single installed model if only one chat model is present.
- **Supervisor CLIs (Verified Read-Only Headless Templates):**
  - **Gemini CLI (`0.55.1`):** `gemini -p "..." -o json --approval-mode plan`
  - **Codex CLI (`0.149.0`):** `codex exec - -s read-only --ephemeral --skip-git-repo-check --color never --output-schema {schema_file} -o {output_file}`
  - **Claude Code:** Included as an **unverified** template (`enabled: false` by default); verify `claude --help` before enabling.
  - Optional per-project `model:` override on any CLI entry passes `-m <model>` without touching `~/.gemini` or `~/.codex/config.toml`.
- **Hard Loop Guardrails (`limits`):**
  - `max_debate_rounds <= 2` (default `1`)
  - `max_local_retries <= 3` (default `3`)
  - `max_review_rounds <= 2` (default `2`)
- **Outbound Secret Redaction:** `telemetry.redact_outbound_payloads: true` redacts common API keys, private keys, JWTs, bearer tokens, and secret assignments before outbound escalation/review/trajectory logging.

---

## Security & Execution Model

> [!WARNING]
> **No VM or Container Sandbox:** ZeroToken's deterministic verification gate (`ast.parse`, `ruff`, `pytest`, `npm test`) executes model-generated code and repository test suites directly in your local Python/OS environment. Only run `zt run` or `zt bench` against repositories you trust, or run inside a disposable container/VM when evaluating untrusted code.

Defense-in-depth guardrails enforced by ZeroToken:
- **Path Containment (`SafePatcher`):** Rejects `..` traversal, absolute paths, drive letters/NTFS ADS (`:`), Windows reserved device names (`CON`, `NUL`, `COM1`, etc.), and edits inside `.git/` or `.zerotoken/`.
- **Command Allowlisting (`verifier/gate.py`):** Rejects shell metacharacters (`&&`, `||`, `;`, `|`, `>`, `<`, backticks, `$()`) and restricts `verification_cmd` to allowlisted runners (`pytest`, `python -m <pytest|unittest|ruff|mypy>`, `ruff`, `mypy`, `npm test|run test|lint|typecheck`, `mvn`).
- **Read-Only Cloud Supervisors:** Gemini and Codex CLI templates run in plan/read-only sandbox modes and cannot directly mutate workspace files.
- **Atomic Snapshot Rollback:** Every patch batch snapshots original bytes in memory (and optionally `.zerotoken/snapshots/<run_id>/`) and rolls back cleanly on patch or verification failure.

---

## Phase 2: QLoRA Trajectory Export Workflow

Whenever a local model fails an initial attempt (or triggers a cloud escalation) and subsequently passes the Deterministic Verification Gate, ZeroToken exports a secret-redacted, deduplicated recovery record to:

```text
.zerotoken/trajectories/verified_fixes.jsonl
```

- Automatically creates `.zerotoken/trajectories/.gitignore` (`*`) so trajectories are never committed accidentally.
- Each JSONL record (`TrajectoryRecord`, `schema_version: 1`) includes:
  - `record_id`, `created_at`, `run_id`, `subtask_id`
  - `task`, `context_slice`, `failed_attempt`, `error_trace`
  - `verified_solution` (unified diff), `model_used`, `fix_source` (`local_retry` | `cloud_escalation`), `supervisor_hint`, `verification_summary`
- **Phase 2 usage:** Feed `verified_fixes.jsonl` directly into an Unsloth / QLoRA SFT or DPO training script (`prompt = task + context_slice + failed_attempt + error_trace`, `target = verified_solution`) to distill supervisor recoveries into your local specialist model.

---

## Reproducible Benchmark Suite & Results

[`benchmarks/tasks.yaml`](benchmarks/tasks.yaml) contains **15 self-contained, stdlib-only Python coding tasks** (`5` Tier-1, `5` Tier-2, `5` Tier-3) with automated `pytest` suites that genuinely fail in their initial state.

Each `(task, mode)` pair executes inside a fresh isolated temporary Git repository and is graded by an un-mocked ground-truth `pytest -q` oracle that restores immutable test files before scoring:
- **`local`**: `ZeroTokenOrchestrator` forced to `--tier 1` (`0` cloud calls).
- **`hybrid`**: `ZeroTokenOrchestrator` in `--tier auto` (full 3-Tier pipeline).
- **`cloud`**: Frontier Supervisor CLI baseline using the active CLI adapter + `SafePatcher` + `verifier/gate.py` with identical retry bounds.

Reproduce and export both Markdown and CSV comparison reports:

```bash
zt bench --suite benchmarks/tasks.yaml --modes local,hybrid,cloud --output .zerotoken/benchmarks/
```

### Measured Baseline Results (`qwen2.5-coder:7b` + Codex CLI `gpt-5.6-luna`)

Measured on Windows with local Ollama (`qwen2.5-coder:7b`) and Codex CLI (`gpt-5.6-luna`) using the tamper-proof SHA-256 oracle (`reference_solution` verified `15/15 PASS`):

**1. Tier 1 Full 5-Task Local-Only Run (`0` cloud tokens):**
- **Pass Rate:** `40.0%` (`2/5` solved completely offline: `t1_bugfix_discount` in `13.3s` / 1 call, `t1_rename_symbol` in `24.4s` / 2 calls; 3 tasks failed local edge-case assertions).

**2. Cross-Mode Sample (`t1_bugfix_discount`, `t2_refactor_csv_pipeline`, `t3_concurrency_job_queue`):**

| Task | Tier | `local` (`--tier 1`) | `hybrid` (`--tier auto`) | `cloud` (Codex Baseline) | Hybrid vs Cloud (Solved-by-Both) |
| --- | :---: | --- | --- | --- | --- |
| `t1_bugfix_discount` | T1 | **PASS** (`14.3s`, `0` cloud tok) | **PASS** (`6.99s`, `0` cloud tok) | **PASS** (`18.3s`, `1,197` est. tok) | **100% cloud savings, 2.6x faster** |
| `t2_refactor_csv_pipeline` | T2 | FAIL (`78.7s`) | FAIL (`116.4s`, `2,896` est. tok) | **PASS** (`122.9s`, `4,992` est. tok) | Cloud solved; local 7B hit retry cap |
| `t3_concurrency_job_queue` | T3 | FAIL (`84.2s`) | FAIL (`348.3s`, `10,240` est. tok) | **PASS** (`86.8s`, `2,308` est. tok) | Cloud solved; local 7B hit retry cap |

> **Token Accounting Note:** Cloud tokens are labeled `cli_reported` when extracted from CLI telemetry, `input_only_estimate` (`len(stdin) // 4`, `0` output tokens) when a CLI omits token counts, or `mixed` when combined. **Real Cloud Savings %** is computed strictly over tasks solved (`PASS`) by **both** the target mode and `cloud` baseline (`N/A` if a mode solved `0` tasks, no mutually solved tasks exist, or `cloud` mode was not run).

---

## Development & Verification

```bash
# Install dev + ui extras so FastAPI Web UI API tests execute instead of skipping
pip install -e ".[dev,ui]"

# Fast offline unit, CLI, and UI API test suite
python -m pytest -m "not slow" -q

# Slow integration checks (live subprocess & 15-task initial-failure + reference-solution verification)
python -m pytest -m slow -q

# Lint, formatting & strict type checking
ruff check src benchmarks tests scripts
ruff format --check src benchmarks tests scripts
mypy --strict src benchmarks
```

---

## Known Limitations

- **Windows-First Primary Target:** End-to-end development and `.CMD` shim handling were built Windows-first; CI exercises both `windows-latest` and `ubuntu-latest` on Python 3.11 and 3.13, while macOS is not exercised in CI.
- **7B Local Model Ceiling:** Small local models (e.g., `7B` parameters) reliably handle localized bugfixes and focused edits, but struggle on multi-module refactors or concurrency fixes without Supervisor DAG planning or escalation hints.
- **Small Benchmark Repositories:** The bundled 15-task suite (`benchmarks/tasks.yaml`) evaluates self-contained stdlib-only Python repos rather than large, polyglot production monorepos.
- **Router-Aligned Task Wording:** In `--tier auto` mode, the deterministic Complexity Gate uses keyword and candidate-file heuristics; ambiguous or tersely worded prompts may route suboptimally unless overridden explicitly with `--tier 1|2|3`.
