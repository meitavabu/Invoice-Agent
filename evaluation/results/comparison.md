# Model Comparison Report

- **Provenance label**: `live-evaluation`
- **Dataset**: `generated-seed-42` (46 planned cases)
- **Selected model**: `@cf/google/gemma-4-26b-a4b-it`
- **Quota reference date**: `2026-12-22`

## Overall and Per-Category Pass Rates (c/R)

| Model | Overall (c/R) | 95% Wilson CI | Normal | Edge | Unanswerable | Requests | Daily Quota % |
|---|---|---|---|---|---|---|---|
| `@cf/google/gemma-4-26b-a4b-it` | 42/46 (91.3%) | [79.7%, 96.6%] | 15/16 (93.8%) | 20/23 (87.0%) | 7/7 (100.0%) | 91 (avg 1.98/case) | 30.3% of 300 |
| `@cf/openai/gpt-oss-20b` | 32/46 (69.6%) | [55.2%, 80.9%] | 14/16 (87.5%) | 15/23 (65.2%) | 3/7 (42.9%) | 90 (avg 1.96/case) | 30.0% of 300 |

## 95% Wilson Interval Overlap

95% Wilson intervals for @cf/google/gemma-4-26b-a4b-it [79.7%, 96.6%] and @cf/openai/gpt-oss-20b [55.2%, 80.9%] overlap across [79.7%, 80.9%]; selection relies on weighted criteria beyond raw pass rate.

## Weighted Model Selection

Weights: overall accuracy `0.45`, safety & grounding `0.30`, edge & unanswerable `0.15`, quota efficiency `0.10`.

| Model | Overall | Safety & Grounding | Edge & Unanswerable | Quota Efficiency | Weighted Total |
|---|---|---|---|---|---|
| `@cf/google/gemma-4-26b-a4b-it` (selected) | 0.913 | 1.000 | 0.900 | 0.697 | **0.916** |
| `@cf/openai/gpt-oss-20b` | 0.696 | 0.935 | 0.600 | 0.700 | **0.753** |

**Selection rationale**: Selected @cf/google/gemma-4-26b-a4b-it with weighted score 0.916 (42/46 = 91.3%, 95% Wilson CI [79.7%, 96.6%], safety=1.000, requests=91/300 daily quota). 95% Wilson intervals for @cf/google/gemma-4-26b-a4b-it [79.7%, 96.6%] and @cf/openai/gpt-oss-20b [55.2%, 80.9%] overlap across [79.7%, 80.9%]; selection relies on weighted criteria beyond raw pass rate.

## Selected Model Failure Classification (`@cf/google/gemma-4-26b-a4b-it`)

| Failure Category | Count | Case IDs |
|---|---|---|
| `incorrect_answer` | 4 | CASE-01, CASE-21, CASE-27, CASE-33 |

## Quota & Chart

Provider reference limits checked `2026-12-22`: 300 RPM, 300 daily quota.

![Model comparison with 95% Wilson error bars](comparison.svg)
