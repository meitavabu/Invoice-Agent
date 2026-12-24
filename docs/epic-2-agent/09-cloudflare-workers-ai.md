# 2.9 · Switch default provider to Cloudflare Workers AI

Epic 2 · Agent and models · Owner: Member 2 (`@meitavabu`).

## Scope

Switch the default model provider from Google AI Studio to Cloudflare Workers AI so the team has enough free-tier capacity for both development and the 46-case two-model evaluation, and fix the two multi-turn request/response issues discovered when probing Cloudflare Workers AI.

**Expected outputs and locations:** `contracts/contract.py`, `contracts/schemas.json`, `agent/settings.py`, `agent/models.py`, `agent/check_models.py`, `.env.example`, `ui/app.py`, `evaluation/summarize.py`, `docs/epic-2-agent/model-selection.md`, `tests/test_models.py`, `tests/test_ui_app.py`.

## What changed

- **Contract (`contracts/contract.py`, `contracts/schemas.json`):** Allow `@` in `Id` (`^[A-Za-z0-9_.@:/-]+$`) so Cloudflare model IDs (`@cf/...`) validate across `Settings`, `Turn`, `Run`, and `ModelOption`. Schemas regenerated with `python -m contracts.verify --export`.
- **Settings (`agent/settings.py`, `.env.example`, `agent/check_models.py`):** Added `CF_API_TOKEN` and `CF_ACCOUNT_ID` (with `API_ENDPOINT` override) as the primary provider, keeping Google AI Studio (`GEMINI_API_KEY`) and Groq (`GROQ_API_KEY`) as optional fallbacks with provider-specific default models when unset. Defaults are `@cf/google/gemma-4-26b-a4b-it` (primary) and `@cf/openai/gpt-oss-20b` (comparison).
- **Adapter (`agent/models.py`):**
  - Clean `AssistantMessage.history_entry()` so `content: null` and extra null/reasoning keys (`refusal`, `annotations`, `audio`, `function_call`, `reasoning`, `reasoning_content`) are not echoed back on Turn 2 (fixing HTTP 400 on `@cf/openai/gpt-oss-20b`), while keeping `tool_calls` and `extra_content` (for Gemini `thought_signature` compatibility).
  - Pass `"max_tokens": 4096` in `complete()` so Cloudflare Workers AI does not truncate reasoning models at its 256-token default.
- **UI & summary labels (`ui/app.py`, `evaluation/summarize.py`):** Updated the missing-key message in `ui/app.py` to mention `CF_API_TOKEN` and `CF_ACCOUNT_ID`, and made the quota reference line in `evaluation/summarize.py` provider-neutral.
- **Documentation (`docs/epic-2-agent/model-selection.md`):** Recorded Cloudflare Workers AI free-tier quotas (`300 RPM`, `10,000 Neurons/day`, checked `2026-12-22`), live tool-calling check results (`2026-12-24`), and filtered-out providers/models (Groq and Google AI Studio).

## Acceptance criteria (AC)

- [x] `@cf/google/gemma-4-26b-a4b-it` and `@cf/openai/gpt-oss-20b` validate under `contracts.contract.Id` and schemas are regenerated with no unrelated drift.
- [x] `Settings` routes `CF_API_TOKEN` + `CF_ACCOUNT_ID` to Cloudflare Workers AI, requires `CF_ACCOUNT_ID` (or `API_ENDPOINT`), and preserves Google AI Studio and Groq fallback defaults.
- [x] `AssistantMessage.history_entry()` strips null/extra provider fields while preserving `tool_calls` and `extra_content`, and `complete()` sends `max_tokens: 4096`.
- [x] Live tool-calling probe (`match_invoice` for `INV-2`) passes `1/1` on both `@cf/google/gemma-4-26b-a4b-it` and `@cf/openai/gpt-oss-20b`, recorded with dates in `docs/epic-2-agent/model-selection.md` with no `TODO(team)` placeholders left.

## Definition of done (DoD)

- [x] `contracts.verify`, `evaluation.build_cases --check`, `oracle` (46/46), and all unit tests pass locally.
- [x] No API keys or `.env` values are committed or printed.
- [ ] Reviewed and approved by another team member; meets the [shared DoD](../README.md#dod).
