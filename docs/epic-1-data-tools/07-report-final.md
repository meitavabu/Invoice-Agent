# 1.7 · Final technical report and PDF

Epic 1 · Data & tools · Owner: Team Member 1 (`@shirarot24`).

## Scope

Replace every `TODO(team)` in `docs/report.md` with verified repository facts and confirmed team/live-test facts, keep all five parts in order, update `tests/test_report.py` for the Cloudflare Workers AI models, and rebuild `report.pdf` (2–3 pages) and `site/assets/report.pdf`.

**Inputs and contract:** `docs/report.md`, `docs/epic-2-agent/model-selection.md`, `docs/epic-2-agent/08-loose-ids.md`, `evaluation/results/comparison.md`, `evaluation/results/failures.md`, `evaluation/results/gemma-4-26b-a4b-it.jsonl`, `evaluation/build_report.py`, `evaluation/build_site.py`.

**Expected outputs and locations:** `docs/epic-1-data-tools/07-report-final.md`, `docs/epic-1-data-tools/README.md`, `docs/report.md`, `report.pdf`, `site/assets/report.pdf`, `tests/test_report.py`, `evaluation/build_report.py`.

## Acceptance criteria (AC)

- [x] Zero `TODO(team)` markers remain in `docs/report.md` and all five parts stay in order (`## 1.` through `## 5.`).
- [x] Every number and provider limit in `docs/report.md` traces to a repository file (`evaluation/results/comparison.md`, `evaluation/results/failures.md`, `docs/epic-2-agent/model-selection.md`, `evaluation/results/gemma-4-26b-a4b-it.jsonl`) or verified live facts, with check dates preserved and no ungrounded "reliable" claim without its confidence interval.
- [x] `tests/test_report.py` checks `@cf/google/gemma-4-26b-a4b-it` and `@cf/openai/gpt-oss-20b` and runs with 0 skipped tests.
- [x] `report.pdf` and `site/assets/report.pdf` are rebuilt at 2–3 pages and match each other byte-for-byte.
- [x] Full git history secret scan returns `0` matches.

## Definition of done (DoD)

- [x] `uv run python -m contracts.verify` and `uv run python -m unittest discover -s tests` pass with 0 skipped tests in `tests/test_report.py`.
- [ ] PR is reviewed and approved by two teammates (`@meitavabu` and `@OhadRosenson`) and meets the [shared DoD](../README.md#dod).
