---
name: python-housekeeping-review
description: >-
  Read-only Python repository and module housekeeping review for Croc-Trader
  (simplification, DRY, dead code, legacy debt, performance, maintainability,
  dependencies, tests, docs) returning a prioritized report with HK-XX IDs.
  Use for proactive codebase health checks, tech-debt inventories, or cleanup
  reviews ("housekeeping", "Altlasten", "Aufräumen"). Never modifies files.
  Do not use for active change-set/PR gates (use python-auditor), security
  audits (use python-security), bug debugging, or direct refactoring.
---

# Python Housekeeping Review

## Mode (Strict Read-Only)

* **Allowed:** Reading files, workspace-relative search (`rg`, `find ./`, `wc`),
  read-only git (`git status --porcelain`, `git diff`, `git log`), and
  repo-local `.venv` static tools without cache writes:
  * `.venv/bin/ruff check --no-fix --no-cache <scope>`
    (note: `.` skips `scripts/` due to `pyproject.toml` `exclude`; pass
    `scripts/` explicitly to lint scripts)
  * `.venv/bin/mypy --no-incremental --cache-dir=/dev/null <scope>`
    (note: `pyproject.toml` targets `app/`; scanning `scripts/` requires
    `--explicit-package-bases` or single-file targets to avoid duplicate
    module-name errors)
  * `.venv/bin/vulture` — **always** run whole-program using `pyproject.toml`
    (which includes `vulture_whitelist.py`), then filter output to `<scope>`.
    Never run Vulture on an isolated subdirectory; cross-module callers would
    appear as false positives. Vulture does not flag stale
    `vulture_whitelist.py` entries—verify those via `rg`.
* **Prohibited:**
  * Creating, editing, moving, formatting, or deleting repository files.
  * Global binaries (`ruff`, `mypy`, `vulture` outside `.venv/bin/`).
  * Mutating flags (`--fix`) or `.venv/bin/pre-commit` (runs mutating hooks).
  * Git write operations (commits, branches, resets, stashes).
  * Running `pytest`, application scripts, or profilers without explicit user
    request.
* **Dirty Working Tree:** Unsaved or uncommitted local changes are treated as
  foreign and left untouched.

## Project Context & Guardrails

Apply `.agents/AGENTS.md` (Step 1 architecture reads remain mandatory),
`architecture.md`, `references/architecture.md`, and `.agents/rules/python.md`
without duplicating them here:

1. **Preserve Behavior & Domain Invariants:** Flag any potential change to
   public APIs, CLI/exit codes, config/env vars, serialization, or Croc-Trader
   invariants (synchronous EOD / no `asyncio` outside `app/mcp/sync_bridge.py`,
   `Decimal` monetary precision, zero lookahead-bias, deterministic SL/TP
   collision order, idempotent EOD runs, atomic CSV export, Functional Core /
   Imperative Shell).
2. **Simplicity Over Abstraction:** No new abstractions or dependencies when
   local direct code is clearer. No style-preference findings. Respect
   `python.md §2` Legacy Code Policy and documented `pyproject.toml`
   `per-file-ignores`—distinguish intentional legacy exceptions from genuine
   debt.
3. **Dynamic Usage Check:** Before proposing deletion, check repo-wide callers
   and Croc-Trader entry points: Flask routes (`app/routes/`), APScheduler jobs
   (`app/services/setup.py`), MCP tools (`app/mcp/`), Jinja2 templates
   (`app/templates/`), `Strategies` enum dispatch (`app/const.py`),
   `vulture_whitelist.py`, `run.py`, `gunicorn.conf.py`, `getattr`/`importlib`,
   and decorators. If dynamic usage cannot be ruled out, mark `Needs Verification`.
4. **No Speculative Speedups:** Never promise speedup percentages without
   measurement. Separate provably redundant work from scaling-dependent
   hypotheses and weigh readability/memory trade-offs.
5. **High-Value Targets Outside Pre-Commit:** Because `.pre-commit-config.yaml`
   already enforces `ruff`, `mypy`, and `vulture` on `app/`, pay special
   attention to uncovered areas: `scripts/` (excluded from Ruff/MyPy),
   `test/` fixture duplication, stale `vulture_whitelist.py` entries, and
   `requirements.txt` / `requirements-dev.txt`.

## Standard Excludes

Exclude from housekeeping targets (inspect only as context if needed):
`.venv/`, `venv/`, `__pycache__/`, `.git/`, `build/`, `dist/`, `.mypy_cache/`,
`.ruff_cache/`, `.pytest_cache/`, `mutants/`, `data/`, `logs/`, `tws/`,
`brain/`, `tvDatafeed/`, `.agents/`, `app/templates/`, `bandit-report.json`,
lockfiles, and generated/vendored code.

## Workflow

### Step 1 — Baseline, Scope & Triage

1. Record baseline `git status --porcelain` (for the read-only completion gate).
2. Read `pyproject.toml`, `requirements.txt`, and `requirements-dev.txt`
   alongside the Step 1 architecture documents.
3. **Triage (> 30 Python files):**
   * If the user named a sub-scope (package, directory, or diff), inspect that
     scope plus direct callers.
   * If no sub-scope was named and no full scan was explicitly requested,
     produce a compact module inventory (packages, `.py` counts, entry points,
     high-level hotspots) and ask the user to pick a scope before deep reading.

### Step 2 — Read-Only Static Pre-Check & Targeted Reading

1. Run applicable `.venv/bin/*` read-only commands on the scope (whole-program
   for `vulture`, filtered to scope).
2. Verify every tool output against actual source code; never report raw tool
   output unverified.
3. Read central modules, entry points, and flagged code in context.

### Step 3 — Validate, Classify & Prioritize

1. Search repo-wide references and dynamic entry points for every candidate.
2. **Verify every proposed fix against each affected call site:**
   * For refactoring/replacement proposals (e.g., `.iterrows()` -> `.itertuples()`),
     inspect every listed site's actual access pattern and signature so the
     proposal fits all sites (or split/drop mismatched sites).
   * For consolidation proposals, check payload keys, schemas, and return
     contracts across all sibling callers to prevent silent API drift.
   * For bundled/counted findings (`rg -c`), verify that the counted sites
     actually share the same domain semantics rather than merely the same syntax.
   * For dependency/stdlib-migration findings, check implicit runtime backends
     (e.g., `pd.read_html` -> `lxml`), `Dockerfile` OS prerequisites (e.g.,
     `tzdata`), and transitive metadata (`importlib.metadata.requires`).
3. Assign evidence level (`Confirmed` | `Likely` | `Needs Verification`) and
   independent ratings (`Impact`, `Risk`, `Effort`) per
   [references/report-template.md](./references/report-template.md).
4. Cap at **10–15 findings** by bundling recurring patterns. Do not pad clean
   areas. Sort by `Impact` descending, then `Risk` ascending; explicitly flag
   high-impact + high-risk items rather than downgrading them.

### Step 4 — Deliver Report

Follow [references/report-template.md](./references/report-template.md) and
`.agents/rules/concise.md` in the user's language. For reports with more than
5 findings, write a Markdown artifact and present a concise executive summary
in chat.

## Completion Gate & Handoff

Before outputting the report, verify:

* Re-run `git status --porcelain`: output is identical to Step 1 baseline
  (confirms zero modified or untracked files; note that `.gitignore`d caches
  are prevented by `--no-cache`, `--cache-dir=/dev/null`, and
  `PYTHONDONTWRITEBYTECODE=1` if running `.venv/bin/python`).
* Every finding has `path:line`, symbol, evidence level, risks, and
  pre-implementation verification; zero unproven deletion or speedup claims.
* Every proposed fix is verified compatible with all listed call sites,
  sibling payload contracts, and runtime/container prerequisites.
* Dynamic usage, behavioral risks, and unexecuted checks (`pytest`, profiling)
  are explicitly stated.
* Sequential `HK-01`..`HK-15` IDs, max 15 findings, zero style noise.

**Handoff:** Do not implement findings in the same turn. Once the user selects
specific `HK-XX` IDs, hand execution off to `python-craftsman` + `python-tester`
(+ `python-auditor`) under `.agents/AGENTS.md` Hard Scope Lock.
