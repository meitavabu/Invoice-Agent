# 4.9 · Live 46-case evaluation results (Cloudflare Workers AI)

Epic 4 · Evaluation & Delivery · Owner: Team Member 4 (`@OhadRosenson`).

## Scope

Run the official 46-case live evaluation on the two Cloudflare Workers AI models at the exact same `main` commit ([`266a623`](https://github.com/meitavabu/Invoice-Agent/commit/266a623a1d238ff16be15b6ff4df6adc3cc7a36d), full SHA `266a623a1d238ff16be15b6ff4df6adc3cc7a36d`), without editing `evaluation/cases.json` or `agent/prompts.py`, and publish the JSONL logs, comparison artifacts, and failure analysis.

**Expected output and location:** `evaluation/results/gemma-4-26b-a4b-it.jsonl`, `evaluation/results/gpt-oss-20b.jsonl`, `evaluation/results/comparison.{md,json,svg}`, `evaluation/results/failures.md`, `evaluation/results/README.md`.

## Results summary

| Model | Passed (c/R) | 95% Wilson CI | Normal | Edge | Unanswerable | Requests | Time (total / per case) |
|---|---|---|---|---|---|---|---|
| `@cf/google/gemma-4-26b-a4b-it` | 42/46 (91.3%) | [79.7%, 96.6%] | 15/16 | 20/23 | 7/7 | 91 | 659.54 s / 14.34 s |
| `@cf/openai/gpt-oss-20b` | 32/46 (69.6%) | [55.2%, 80.9%] | 14/16 | 15/23 | 3/7 | 90 | 241.09 s / 5.24 s |

The 95% Wilson intervals overlap narrowly across `[79.7%, 80.9%]`, so selection rests on weighted criteria (`0.916` vs `0.753`), where `@cf/google/gemma-4-26b-a4b-it` leads on safety & grounding (`1.000`, 0 fabrications) and edge/unanswerable handling.

## Acceptance criteria (AC)

- [x] Both JSONL files contain exactly 46 unique case IDs matching `evaluation/cases.json` and share `revision == "266a623"`.
- [x] `evaluation/results/comparison.{md,json,svg}` generated with `evaluation.summarize` and verified by hand against `grep -c '"passed": *true'` and `wilson_interval`.
- [x] All 4 failed cases of `@cf/google/gemma-4-26b-a4b-it` are inspected and classified in `evaluation/results/failures.md` with the Wilson interval overlap interpretation.
- [x] `evaluation/results/README.md` documents the committed files and exact reproduction commands.

## Definition of done (DoD)

- [x] `contracts.verify` and `unittest discover -s tests` pass with zero unrelated changes.
- [x] PR documents the 3-case budget check, timings, quota/Neuron basis, hand-check, and failure analysis, following the [shared DoD](../README.md#dod).
- [ ] Teammate review approved and PR merged to `main`.
