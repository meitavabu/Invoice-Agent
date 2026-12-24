# Invoice Agent: three-way invoice matching

An AI agent for an accounts-payable accountant. It checks a supplier invoice against
its purchase order and goods receipt, explains every gap with the expected and actual
value, shows the three documents side by side, recommends approve, hold or reject, and
records a decision only after the accountant clicks a button. The interface is in Hebrew.

- [Report](docs/report.md) · [Report (PDF)](report.pdf) · [Landing page source](site/)
- [Contract and matching rules](contracts/README.md) · [Task specs per epic](docs/README.md)
- [Evaluation: how it is run and what is measured](evaluation/results/README.md)

## Requirements

Python 3.13 (pinned in `.python-version`), [uv](https://docs.astral.sh/uv/) and git.

```sh
git config core.hooksPath .githooks     # blocks direct pushes to main, checks branch names
uv python install 3.13
uv sync --locked
uv run python -m contracts.verify       # contract schemas and examples
uv run python -m unittest discover -s tests
```

Everything above runs offline, without a key.

## Key and models

The agent uses two Google AI Studio models through its OpenAI-compatible endpoint:
`gemini-3-flash-preview` (default) and `gemini-3.5-flash-lite` (comparison). Both can be
changed with `PRIMARY_MODEL` and `COMPARISON_MODEL`; see
[model-selection.md](docs/epic-2-agent/model-selection.md).

1. Create a key in [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env` (gitignored) and set `GEMINI_API_KEY=...`.
   In a deployment, put `GEMINI_API_KEY` in the platform's Secrets instead.
3. Check that both models answer and call a tool (one request each):
   `uv run python -m agent.check_models`

Environment variables:

| Name | Required | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | yes | Google AI Studio key |
| `PRIMARY_MODEL`, `COMPARISON_MODEL` | no | the two model IDs shown in the app |
| `AGENT_TODAY` | no | the date the agent treats as today (default: 2026-12-03, the data's scenario date) |
| `INVOICE_AGENT_MODE=fixture` | no | run the UI on three sample invoices without a model |
| `GROQ_API_KEY`, `API_ENDPOINT` | no | alternative provider, used only when no Gemini key is set |

Never commit `.env` or `.streamlit/secrets.toml`. The key is loaded as `SecretStr` and
is never printed.

## Running the app

```sh
uv run streamlit run ui/app.py
```

Without a key the app stops with a message saying which variable to set.

Deploying on Streamlit Community Cloud: main file `ui/app.py`, Python 3.13, and
`GEMINI_API_KEY = "..."` in the app's Secrets. On the free tier the app sleeps when
idle, so the first load can take tens of seconds.

## Evaluation

42 Hebrew questions on the same data the app uses. The full procedure, including how
to stay within the free-tier quota, is in
[evaluation/results/README.md](evaluation/results/README.md).

```sh
uv run python -m evaluation.build_cases --check        # cases.json matches the specs
uv run python -m evaluation.runner --mode oracle       # every case is passable (no key)
uv run python -m evaluation.runner --mode demo-checks  # the checkers catch wrong answers

uv run python -m evaluation.runner --mode live --model-id gemini-3-flash-preview \
  --delay-seconds 15 --output evaluation/results/gemini-3-flash-preview.jsonl
uv run python -m evaluation.runner --mode live --model-id gemini-3.5-flash-lite \
  --delay-seconds 15 --output evaluation/results/gemini-3.5-flash-lite.jsonl
uv run python -m evaluation.summarize \
  --runs evaluation/results/gemini-3-flash-preview.jsonl \
  --runs evaluation/results/gemini-3.5-flash-lite.jsonl \
  --output-dir evaluation/results \
  --quota-daily <per day> --quota-rpm <per minute> --quota-date <YYYY-MM-DD checked>

uv run python -m evaluation.build_report   # docs/report.md -> report.pdf
uv run python -m evaluation.build_site --live-svg evaluation/results/comparison.svg
```

## Layout

| Folder | What is there |
|---|---|
| `contracts/` | the typed contract between tools, agent, UI and evaluation (v1.1), JSON schemas and examples |
| `data/` | `generate.py` (seed 42) and the generated CSV files |
| `tools/` | the four tools: matching, queries, decisions |
| `agent/` | `prompts.py` (the system prompt), `approvals.py` (the agent loop and approval gate), `models.py` (provider adapter), `service.py` (the App used by UI and evaluation) |
| `ui/` | the Streamlit app |
| `evaluation/` | questions, checkers, runner, offline oracle, summary, report and site builders |
| `site/` | the landing page, published by `.github/workflows/pages.yml` |
| `AGENTS.md` | the instructions file for the AI coding tools |
