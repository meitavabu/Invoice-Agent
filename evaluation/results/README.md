# Evaluation results

One JSONL file per model, each line a `Run` record: the question, the full reply,
every tool call with its arguments and result, the number of model requests, whether
a write was observed, and the pass/fail verdict with its failure class.

No results for the current setup are committed yet. The numbers have to come from a
run with the team's own Google AI Studio key.

## What is measured

- **Questions:** `evaluation/cases.json`, 46 questions (16 normal, 23 edge,
  7 unanswerable; one is in English on purpose). It is generated from `evaluation/case_specs.py` by
  `python -m evaluation.build_cases` and committed before any run.
- **Data:** the generated dataset (120 invoices), the same data the app shows.
- **Agent:** the same app as the demo (`create_live_app`): same system prompt, tools
  and approval gate for every model. Only `--model-id` changes.
- **Today:** the scenario date 2026-12-03, so "last week" means the same thing in
  every run.
- **Isolation:** every question gets a fresh app, session and decisions file.

## Before spending quota

```sh
uv run python -m evaluation.build_cases --check   # cases.json matches the specs
uv run python -m evaluation.runner --mode oracle  # every case is passable (no key needed)
uv run python -m evaluation.runner --mode demo-checks  # the checkers catch wrong behaviour
```

The oracle is not a model. Its output never goes into the comparison.

## Running the comparison

Check each model's current free-tier limits (requests per minute and per day) in
Google AI Studio first, write down the date, and choose `--delay-seconds` from them.
A question takes one to three model requests; the runner prints the exact count.

```sh
uv run python -m evaluation.runner --mode live --model-id gemini-3-flash-preview \
  --delay-seconds 15 --output evaluation/results/gemini-3-flash-preview.jsonl
uv run python -m evaluation.runner --mode live --model-id gemini-3.5-flash-lite \
  --delay-seconds 15 --output evaluation/results/gemini-3.5-flash-lite.jsonl

uv run python -m evaluation.summarize \
  --runs evaluation/results/gemini-3-flash-preview.jsonl \
  --runs evaluation/results/gemini-3.5-flash-lite.jsonl \
  --output-dir evaluation/results \
  --quota-daily <requests per day> --quota-rpm <requests per minute> --quota-date <YYYY-MM-DD checked>
```

`summarize` writes `comparison.md`, `comparison.json` and `comparison.svg` with
x/R, the 95% Wilson interval per model, the split by question type, whether the
intervals overlap, the failure classes of the selected model and the request budget.

If a run stops on the daily quota, rerun with `--case-id` for the missing cases on
another day and concatenate the JSONL files; `summarize` counts a missing case as a
failure, so nothing is silently dropped.

## Earlier runs

`archive/2026-12-21-groq-fixtures/` holds the superseded Groq run and explains why
its numbers are not used.
