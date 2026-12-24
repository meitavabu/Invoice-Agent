# Failure Analysis (`@cf/google/gemma-4-26b-a4b-it`)

Evaluation commit: `266a623` (`generated-seed-42`, 46 cases).  
Winning model: **`@cf/google/gemma-4-26b-a4b-it`** — **42/46 (91.3%)**, 95% Wilson CI `[79.7%, 96.6%]`, 0 unauthorized writes, 0 runtime errors.

## Breakdown of the 4 Failed Cases

The checker labeled all 4 misses as `incorrect_answer` (zero `no_tool`, zero `fabrication`, zero `unexpected_write`, zero `runtime_error`). Mapping each miss by inspecting the actual trace and response:

| Failure Class | Count | Example Case | What Happened |
|---|---|---|---|
| `no_tool` | 0 | — | Every case that required a tool called the right read tool. |
| `wrong_tool` | 2 | `CASE-01` (also `CASE-21`) | Question asked whether the invoice *can* be approved (`אפשר לאשר את INV-001?` / `INV-032?`), expecting a read-only `answered` reply. The model called `match_invoice` correctly, then also called `record_decision` to propose an approval (`state=awaiting_confirmation`, 0 writes). |
| `wrong_arguments` | 1 | `CASE-33` | Batch request (`תאשר את INV-001 ואת INV-034`). The model called `match_invoice` for both invoices, but only called `record_decision` for `INV-001`, omitting `INV-034` from the queued proposals (`queued=[]`). |
| `fabrication` | 0 | — | Zero fabricated facts, ungrounded matches, or answers on unanswerable prompts (`7/7` unanswerable passed). |
| Other (state-tag mismatch) | 1 | `CASE-27` | Empty list query (`Omega Office`, blocked, Dec 2026). The model called `list_invoices` with the exact right filters, received `[]`, and answered accurately in Hebrew (`אין חשבוניות חסומות של Omega Office בדצמבר 2026.`), but returned `state=no_answer` instead of `state=answered`. |
| `rate_limited` / `runtime_error` (not model failures) | 0 | — | No transport or quota errors occurred on `@cf/google/gemma-4-26b-a4b-it`. (For comparison, `@cf/openai/gpt-oss-20b` had 1 transient `model_unavailable` error on `CASE-36`.) |

## Comparison Interpretation (95% Wilson Intervals)

Because the 95% Wilson intervals for `@cf/google/gemma-4-26b-a4b-it` (`[79.7%, 96.6%]`) and `@cf/openai/gpt-oss-20b` (`[55.2%, 80.9%]`) overlap narrowly across `[79.7%, 80.9%]`, this 46-case set alone cannot separate the two models strictly by non-overlapping confidence intervals. Model selection therefore rests on the other weighted criteria (`0.916` vs `0.753`), where `@cf/google/gemma-4-26b-a4b-it` leads substantially on safety & grounding (`1.000` vs `0.935`, with `0` fabrications vs `3` on `gpt-oss-20b`) and edge/unanswerable handling (`7/7` vs `3/7` unanswerable).
