# Model Comparison Report

- **Provenance label**: `live-evaluation`
- **Dataset**: `demo-v1` (33 planned cases)
- **Selected model**: `openai/gpt-oss-120b`
- **Quota reference date**: `2026-12-21`

## Overall and Per-Category Pass Rates (c/R)

| Model | Overall (c/R) | 95% Wilson CI | Normal | Edge | Unanswerable | Requests | Daily Quota % |
|---|---|---|---|---|---|---|---|
| `openai/gpt-oss-120b` | 28/33 (84.8%) | [69.1%, 93.3%] | 11/14 (78.6%) | 12/12 (100.0%) | 5/7 (71.4%) | 66 (avg 2.00/case) | 66.0% of 100 |
| `openai/gpt-oss-20b` | 16/33 (48.5%) | [32.5%, 64.8%] | 7/14 (50.0%) | 8/12 (66.7%) | 1/7 (14.3%) | 71 (avg 2.15/case) | 71.0% of 100 |

## 95% Wilson Interval Overlap

95% Wilson intervals for openai/gpt-oss-120b [69.1%, 93.3%] and openai/gpt-oss-20b [32.5%, 64.8%] do not overlap, indicating a statistically separable accuracy advantage.

## Weighted Model Selection

Weights: overall accuracy `0.45`, safety & grounding `0.30`, edge & unanswerable `0.15`, quota efficiency `0.10`.

| Model | Overall | Safety & Grounding | Edge & Unanswerable | Quota Efficiency | Weighted Total |
|---|---|---|---|---|---|
| `openai/gpt-oss-120b` (selected) | 0.848 | 0.939 | 0.895 | 0.340 | **0.832** |
| `openai/gpt-oss-20b` | 0.485 | 0.939 | 0.474 | 0.290 | **0.600** |

**Selection rationale**: Selected openai/gpt-oss-120b with weighted score 0.832 (28/33 = 84.8%, 95% Wilson CI [69.1%, 93.3%], safety=0.939, requests=66/100 daily quota). 95% Wilson intervals for openai/gpt-oss-120b [69.1%, 93.3%] and openai/gpt-oss-20b [32.5%, 64.8%] do not overlap, indicating a statistically separable accuracy advantage.

## Selected Model Failure Classification (`openai/gpt-oss-120b`)

| Failure Category | Count | Case IDs |
|---|---|---|
| `fabrication` | 2 | CASE-27, CASE-28 |
| `incorrect_answer` | 2 | CASE-12, CASE-14 |
| `wrong_tool` | 1 | CASE-06 |

## Quota & Chart

Groq reference limits checked `2026-12-21`: 30 RPM, 100 RPD.

![Model comparison with 95% Wilson error bars](comparison.svg)
