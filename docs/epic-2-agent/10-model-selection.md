# 2.10 · Weighted model selection table

Epic 2 · Agent and models · Owner: Member 2 (`@meitavabu`).

## Scope

Add the weighted model selection table (Class 5, Part B: filter first, then score `S = Σ w·s`) to `docs/epic-2-agent/model-selection.md`, using only measured values from the official Phase 4 evaluation ([`rev=266a623`](https://github.com/meitavabu/Invoice-Agent/commit/266a623a1d238ff16be15b6ff4df6adc3cc7a36d)), Cloudflare Workers AI free-tier quotas (checked `2026-12-22`), full 46-case run timings ([PR #36](https://github.com/meitavabu/Invoice-Agent/pull/36)), and two human reviewers' Hebrew quality scores (`Meitav Abu` and `Shira Rot`).

**Expected outputs and locations:** `docs/epic-2-agent/model-selection.md`, `docs/epic-2-agent/10-model-selection.md`, `docs/epic-2-agent/README.md`.

## What changed

- Added the **`טבלת בחירת מודלים משוקללת (שיעור 5, חלק ב׳)`** section to `docs/epic-2-agent/model-selection.md` with explicit 1–5 scoring rules, weights summing to `1.00`, measured values with sources, scores `s`, and final weighted score `S = Σ w·s`.
- Documented the step-by-step arithmetic of `S` for both models so a second team member can independently verify it:
  - `@cf/google/gemma-4-26b-a4b-it`: `0.45×4.57 + 0.25×4.65 + 0.15×3.48 + 0.15×1.83 = 2.0565 + 1.1625 + 0.5220 + 0.2745 = 4.0155 ≈ 4.02` *(unrounded: `4.0135 ≈ 4.01`)*.
  - `@cf/openai/gpt-oss-20b`: `0.45×3.48 + 0.25×2.95 + 0.15×3.50 + 0.15×5.00 = 1.5660 + 0.7375 + 0.5250 + 0.7500 = 3.5785 ≈ 3.58` *(unrounded: `3.5777 ≈ 3.58`)*.
- Added a summary line of filtered-out providers/models (Groq, Google AI Studio Gemini and Gemma) with check dates and reasons.
- Added the two-sentence selection rationale aligned with `evaluation/results/failures.md` (narrow 95% Wilson CI overlap across `[79.7%, 80.9%]`, so selection follows `S`).
- Confirmed `@cf/google/gemma-4-26b-a4b-it` is already configured as `PRIMARY_MODEL` in `agent/settings.py` (no code change required).

## Acceptance criteria (AC)

- [x] Weighted table in `docs/epic-2-agent/model-selection.md` has one row per criterion, one column per model, weight column summing to `1.00`, measured values with sources, explicit 1–5 scoring rules, and final `S = Σ w·s` row.
- [x] Filtered-out providers and models are summarized in one line with dated reasons.
- [x] Selection rationale is consistent with `evaluation/results/failures.md` and explains the 95% Wilson CI overlap across `[79.7%, 80.9%]`.
- [x] Confirmed that the selected model (`@cf/google/gemma-4-26b-a4b-it`) already matches `PRIMARY_MODEL` in `agent/settings.py`.

## Definition of done (DoD)

- [x] `uv run python -m contracts.verify` and `uv run python -m unittest discover -s tests` pass locally.
- [x] No API keys, `.env` contents, or fabricated measurements were added.
- [ ] Reviewed and approved by `@shirarot24` (including independent check of the arithmetic); meets the [shared DoD](../README.md#dod).
