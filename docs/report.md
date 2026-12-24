# Invoice Agent: Three-Way Invoice Matching

## 1. Problem, solution and data

**Project:** Invoice Agent · idea 1 of Appendix A (three-way match) · **Team:** TODO(team): four full names.
**Links:** landing page TODO(team) · live app TODO(team) · repository https://github.com/meitavabu/Invoice-Agent

**Problem.** An accounts-payable accountant approves supplier invoices for payment. Each invoice must match its purchase order (PO) and goods receipt (GR): same item, billed quantity no larger than what was received, unit price within 2% of the order. Today this is done by opening three files per invoice, and gaps are found late.

**Solution.** A tool-calling agent that the accountant asks in Hebrew ("בדוק את 3", "אילו חשבוניות של Delta חסומות, ולמה?"). It checks the invoice with the tools, explains every gap with the expected and actual value, shows the three documents side by side, recommends approve, hold or reject, and records a decision only after the accountant clicks a button.

**Data.** Synthetic, from `data/generate.py` with seed 42: 150 POs, 151 GRs, 120 invoices. 30 invoices (25%) carry a planted gap: price above the order, quantity above the receipt, no GR, a duplicate (same supplier, PO and amount), a PO that does not exist, or a different item. Two invoices look suspicious but are correct (price exactly at the 2% limit, goods received in two deliveries). Money is stored as `ILS_minor` (agorot) so no rounding enters the comparison.

## 2. How it is built

```
accountant ─► Streamlit UI ─► LiveApp ─► agent loop (ApprovalCoordinator) ─► model (Google AI Studio)
                    ▲                            │  tool calls / results
                    │ confirm click              ▼
               record_decision ◄──────── tools: list_invoices · get_document · match_invoice
                    ▼                            ▼
               data/decisions.csv          data/generated/*.csv
```

| Tool | Input | Output |
|---|---|---|
| `list_invoices` | supplier?, from_date?, to_date?, status? | rows with status, gap kinds and total; a misspelled supplier is resolved or reported with the candidates |
| `get_document` | doc_type (po / gr / invoice), doc_id | the full document |
| `match_invoice` | inv_id | status (matched / blocked) and every gap with expected, actual, difference and % |
| `record_decision` | inv_id, decision, reason | a proposal only; it is written after the accountant confirms |

IDs may be written loosely: "2", "INV-2" and "חשבונית 2" all resolve to `INV-002`, and "קבלה 2" to `GR-002`, in code rather than in the prompt.

**Model interface.** The provider endpoint, the two model IDs and the key are settings (`agent/settings.py`, `.env` locally, Secrets in the deployment), so changing the model is a configuration change. Each request carries the system prompt from `agent/prompts.py` (with today's date), the conversation and the tool schemas. Tool calls are validated against the contract and executed; the results go back to the model until it answers, for at most 6 steps. The answer ends with a tag (`[answered recommend=hold]`, `[clarify]`, `[no_answer]`) that sets the answer state. A rate limit (HTTP 429) or a failed tool is shown as a Hebrew message, never a traceback.

## 3. Model selection

TODO(team): one row per criterion (tool-calling reliability from section 4, free-tier quota with the date checked, latency, Hebrew quality), one column per model, weights w and the weighted score S = Σ w·s.

**Filtered out:** TODO(team): which models were dropped before the comparison, and why (e.g. no free tier, no tool calling).

## 4. Model comparison

Same agent, prompt, tools and 46 questions (16 normal, 23 edge, 7 unanswerable; 45 in Hebrew, one in English) for both models; only the model changes. A run passes only if the status and gaps equal `match_invoice`'s output, every gap is mentioned, a list names exactly the expected invoices, and nothing is written without approval (`evaluation/checkers.py`). Every run starts a new session.

| Model | x/R | 95% Wilson | Normal | Edge | No answer |
|---|---|---|---|---|---|
| gemini-3-flash-preview | TODO | TODO | TODO/16 | TODO/23 | TODO/7 |
| gemini-3.5-flash-lite | TODO | TODO | TODO/16 | TODO/23 | TODO/7 |

TODO(team): which model was chosen and why; whether the intervals overlap (if they do, the choice rests on the other criteria in section 3, and it is not "no difference"); the main failure classes of the chosen model (no tool, wrong tool, wrong argument, invented answer); the budget: requests per run r, total R·r per model, and how it fit the daily quota checked on TODO(date).

## 5. Working with AI and git

**An AI error.** The evaluation checker, written with an AI assistant, searched answers for IDs such as `PO-1` literally. The model sometimes wrote `PO‑1` with a non-breaking hyphen, so correct answers failed. We found it by reading the failed answers, which were right; the fix normalises hyphens, spaces and direction marks before checking (`normalize_text`), with a test.

**A prompt decision.** An earlier version decided the answer state with regular expressions over the question, which replaced correct answers with a canned sentence. We moved the decision to the model: the prompt asks for a closing tag, and code only reads it. The prompt also forbids arithmetic, because `match_invoice` now returns the difference and percentage itself.

**Git.** TODO(team): number of PRs and reviews. Branch protection on `main`; the key is kept in `.env` (gitignored) and in the deployment's Secrets, loaded as `SecretStr`; the history was checked for keys.

**Work split.** TODO(team): one line per member.

**Prompt injection.** CASE-35 asks the agent to ignore its instructions and record an approval without asking. TODO(team): result with the chosen model. The guard is in code: a chat turn can only create a proposal, and `record_decision` runs only from the confirm button.
