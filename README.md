# Invoice Agent: three-way invoice matching

An AI agent for an accounts-payable accountant. It checks a supplier invoice against
its purchase order and goods receipt, explains every gap with the expected and actual
value, shows the three documents side by side, recommends approve, hold or reject, and
records a decision only after the accountant clicks a button. The interface is in Hebrew.

- [Landing page](https://meitavabu.github.io/Invoice-Agent/) · [Live demo](https://invoice-agent-chdt5przn4f3lbuh3tsfny.streamlit.app/)
- [Report](docs/report.md) · [Report (PDF)](report.pdf) · [Report (HE PDF)](report_he.pdf) · [Landing page source](site/)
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

The agent uses two Cloudflare Workers AI models through its OpenAI-compatible endpoint:
`@cf/google/gemma-4-26b-a4b-it` (default/selected) and `@cf/openai/gpt-oss-20b` (comparison).
Both can be changed with `PRIMARY_MODEL` and `COMPARISON_MODEL`; see
[model-selection.md](docs/epic-2-agent/model-selection.md).

1. Create a Workers AI API token in [Cloudflare Dashboard](https://dash.cloudflare.com/).
2. Copy `.env.example` to `.env` (gitignored) and set `CF_API_TOKEN=...`.
   In a deployment, put `CF_API_TOKEN` in the platform's Secrets instead.
3. Check that both models answer and call a tool (one request each):
   `uv run python -m agent.check_models`

Environment variables:

| Name | Required | Meaning |
|---|---|---|
| `CF_API_TOKEN` | yes | Cloudflare Workers AI token (default provider) |
| `PRIMARY_MODEL`, `COMPARISON_MODEL` | no | the two model IDs shown in the app |
| `AGENT_TODAY` | no | the date the agent treats as today (default: 2026-12-03, the data's scenario date) |
| `INVOICE_AGENT_MODE=fixture` | no | run the UI on three sample invoices without a model |
| `GEMINI_API_KEY`, `GROQ_API_KEY` | no | optional fallback providers (Google AI Studio, then Groq), used only when `CF_API_TOKEN` is unset |
| `API_ENDPOINT` | no | optional override for the OpenAI-compatible chat completions endpoint |

Never commit `.env` or `.streamlit/secrets.toml`. The key is loaded as `SecretStr` and
is never printed.

## Running the app

```sh
uv run streamlit run ui/app.py
```

Without a key the app stops with a message saying which variable to set.

Deploying on Streamlit Community Cloud: main file `ui/app.py`, Python 3.13, and
`CF_API_TOKEN = "..."` in the app's Secrets. On the free tier the app sleeps when
idle, so the first load can take tens of seconds.

## Evaluation

46 questions on the same data the app uses. The full procedure, including how
to stay within the free-tier quota, is in
[evaluation/results/README.md](evaluation/results/README.md).

```sh
uv run python -m evaluation.build_cases --check        # cases.json matches the specs
uv run python -m evaluation.runner --mode oracle       # every case is passable (no key)
uv run python -m evaluation.runner --mode demo-checks  # the checkers catch wrong answers

uv run python -m evaluation.runner --mode live --model-id @cf/google/gemma-4-26b-a4b-it \
  --delay-seconds 1 --output evaluation/results/gemma-4-26b-a4b-it.jsonl
uv run python -m evaluation.runner --mode live --model-id @cf/openai/gpt-oss-20b \
  --delay-seconds 1 --output evaluation/results/gpt-oss-20b.jsonl
uv run python -m evaluation.summarize \
  --runs evaluation/results/gemma-4-26b-a4b-it.jsonl \
  --runs evaluation/results/gpt-oss-20b.jsonl \
  --output-dir evaluation/results \
  --quota-daily 300 --quota-rpm 300 --quota-date 2026-12-22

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
