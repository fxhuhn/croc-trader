# Python Housekeeping Review — Checklist & Report Template

Reference material for `python-housekeeping-review`. Load when structuring
findings and generating the final report.

---

## Review Categories (6 Areas)

1. **Simplification & Control Flow:** Overly complex logic, redundant wrappers
   or conversions, unnecessary checks, deep nesting, unreachable branches,
   custom code replaceable by Python 3.13 stdlib.
2. **DRY & Structure:** Duplicated business, validation, or formatting logic,
   inconsistent patterns, overloaded functions/classes, unclear boundaries,
   risky mutable global state. Recommend consolidation only when concepts are
   domain-coupled; state trade-offs of coupling.
3. **Unused Code & Legacy Debt:** Unused imports/symbols/constants/modules,
   orphaned `scripts/`, stale TODOs, outdated `vulture_whitelist.py` entries,
   obsolete `per-file-ignores`, and Python < 3.13 compatibility workarounds.
4. **Performance & Resources:** Repeated work inside loops, redundant
   compilation/parsing, repeated I/O or SQLite queries, unnecessary full
   materialization of large datasets, avoidable DataFrame copies, unsuitable
   data structures.
5. **Error Handling & Interfaces:** Overly broad `try` blocks, swallowed
   exceptions, inconsistent error paths, missing edge cases, compatibility and
   contract risks (public symbols, CLI, CSV/SQL formats, `settings.yaml`/env).
6. **Dependencies, Config, Tests & Docs:** Unused or redundant entries in
   `requirements.txt` / `requirements-dev.txt`, contradictory config in
   `pyproject.toml` / `settings.yaml`, orphaned or duplicated `test/` fixtures
   and mocks, outdated documentation or examples.

---

## Evidence & Rating Rubric

* **Evidence Status:**
  * `Confirmed`: Directly proven by source code, config, or verified tool output.
  * `Likely`: Strongly indicated by visible code, but not fully verifiable statically.
  * `Needs Verification`: Requires runtime knowledge, tests, or external context.
* **Ratings (independent):**
  * **Impact:** `High` | `Medium` | `Low`
  * **Risk:** `High` | `Medium` | `Low`
  * **Effort:** `S` (local, < 30 min) | `M` (cross-module) | `L` (architectural)
* **Ordering:** `Impact` descending, then `Risk` ascending. Keep `High Impact`
  + `High Risk` clearly flagged instead of downgrading.

---

## Report Template

Translate headings to match the user's language (e.g., German when prompted in
German). Omit irrelevant optional bullets, but **never** omit `Risk & Behavior`
or `Pre-Implementation Check`.

```markdown
# Python Housekeeping Review

## Summary

* **Reviewed Scope:** paths/modules, Python file count, active excludes
* **Findings:** total count (High / Medium / Low impact breakdown)
* **Key Opportunities & Risks:** 2–3 core takeaways
* **Coverage Gaps:** checks not executed (e.g., `pytest`, runtime profiling)

## Findings

### [HK-01] Short Title

* **Category:** Simplification & Control Flow | DRY & Structure | Unused Code & Legacy Debt | Performance & Resources | Error Handling & Interfaces | Dependencies, Config, Tests & Docs
* **Location:** `path/to/file.py:line` (`symbol_name`)
* **Status:** Confirmed | Likely | Needs Verification
* **Rating:** Impact: High/Medium/Low | Risk: High/Medium/Low | Effort: S/M/L
* **Observation:** Concrete code-level evidence
* **Proposal:** Concrete action for a separate implementation step
* **Benefit:** Expected gain (for performance: affected work + relevance)
* **Risk & Behavior:** Behavioral, API, invariant, readability, or memory impact
* **Pre-Implementation Check:** What must be verified before editing

## Unconfirmed Candidates

Items without sufficient static evidence plus the missing verification info
(or `None`).

## Reviewed Areas Without Findings

List only areas actually inspected within scope.

## Tools & Unexecuted Checks

* **Executed (Read-Only):** exact `.venv/bin/*` command + scope
* **Not Executed:** e.g., `pytest`, profiling, MyPy on `scripts/` + reason

## Recommended Execution Order

Short sequence using finding IDs (e.g., low-risk quick wins `HK-01`, `HK-03`
first; behavior-sensitive items after targeted tests).
```
