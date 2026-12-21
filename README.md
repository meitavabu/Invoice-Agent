# Invoice Agent — Three-Way Invoice Matching Assistant

An accounts payable assistant that reconciles supplier invoices (`Invoice`) against purchase orders (`PurchaseOrder`) and goods receipts (`Receipt`), surfaces every numeric and document discrepancy deterministically, and requires explicit confirmation before recording any decision.

- [Project Overview & Epic Map](docs/README.md)
- [API Contract & Matching Rules](contracts/README.md)
- [Technical Report (Markdown)](docs/report.md) · [Technical Report (PDF)](report.pdf)

## Prerequisites

- **Python 3.13** (`>=3.13,<3.14`, pinned in [.python-version](.python-version))
- **uv** package and environment manager
- **Git**

## Local Setup & Verification

From the repository root:

```sh
git config core.hooksPath .githooks
uv python install 3.13
uv sync --locked
uv run python -m contracts.verify
uv run python -m unittest discover -s tests
```

- `git config core.hooksPath .githooks` enables local branch-naming checks and blocks direct pushes to `main`.
- Contract verification, shared JSON example validation, and the unit test suite run completely offline without an API key.

## Groq Model Configuration & Key Security

The project uses GroqCloud Free tier with `openai/gpt-oss-120b` (primary) and `openai/gpt-oss-20b` (comparison). See [docs/epic-2-agent/model-selection.md](docs/epic-2-agent/model-selection.md) for quota limits and model details.

1. Create a free API key at [Groq Console](https://console.groq.com/keys).
2. Copy [.env.example](.env.example) to `.env` at the repository root (already gitignored in [.gitignore](.gitignore)) and set:
   ```sh
   GROQ_API_KEY=your-key-here
   ```
3. For hosted Streamlit deployments, configure `GROQ_API_KEY = "your-key-here"` in Streamlit Secrets instead of `.env`. Process environment variables override `.env`.
4. Verify live model connectivity and tool calling (consumes 1 request per configured model):
   ```sh
   uv run python -m agent.check_models
   ```

Never commit `.env`, `.streamlit/secrets.toml`, or API keys to Git. Settings are loaded via `pydantic.SecretStr` with `hide_input_in_errors=True` in [agent/settings.py](agent/settings.py).

## Reproducible Evaluation & Reporting

Run the deterministic evaluation checks and report builder:

```sh
# 1. Verify 1 passing case + 2 deliberate failure cases (omitted gap & unauthorized write)
uv run python -m evaluation.runner --mode demo-checks

# 2. Run the full 33-case frozen suite against offline reference fixtures
uv run python -m evaluation.runner --mode fixture --output evaluation/results/fixture-runs.jsonl

# 3. Run the full 33-case suite against a live Groq model (requires GROQ_API_KEY)
uv run python -m evaluation.runner --mode live --model-id openai/gpt-oss-120b --delay-seconds 18 --output evaluation/results/openai-gpt-oss-120b.jsonl

# 4. Summarize model runs with 95% Wilson CI, weighted selection, and SVG error-bar chart
uv run python -m evaluation.summarize --runs evaluation/results/openai-gpt-oss-120b.jsonl --runs evaluation/results/openai-gpt-oss-20b.jsonl --output-dir evaluation/results --quota-daily 100 --quota-rpm 30 --quota-date 2026-12-21 --label live-evaluation

# 5. Rebuild report.pdf and static site assets (including live comparison.svg)
uv run python -m evaluation.build_report
uv run python -m evaluation.build_site --live-svg evaluation/results/comparison.svg
```

## Running the Streamlit UI

```sh
uv run streamlit run ui/app.py
```

When `GROQ_API_KEY` is configured (in `.env` or environment/Secrets), the UI runs in live mode via `agent.service.create_live_app` against the 120-invoice dataset in `data/generated/`. Set `INVOICE_AGENT_MODE=fixture` (or omit the key) to run offline against `FixtureApp`.

## Repository Layout

| Component | Responsibility | Key Files |
|---|---|---|
| Shared Contract | Strict Pydantic DTOs, schemas, and JSON reference fixtures | [contracts/contract.py](contracts/contract.py), [contracts/schemas.json](contracts/schemas.json) |
| Model Adapter & Config | Groq adapter (`complete`), `Settings`, and live model check | [agent/models.py](agent/models.py), [agent/settings.py](agent/settings.py), [agent/check_models.py](agent/check_models.py) |
| Evaluation & Report | 33-case frozen suite, checkers, runner, summarizer, and PDF builder | [evaluation/cases.json](evaluation/cases.json), [evaluation/checkers.py](evaluation/checkers.py), [evaluation/runner.py](evaluation/runner.py), [evaluation/summarize.py](evaluation/summarize.py), [evaluation/build_report.py](evaluation/build_report.py) |
| Evaluation Results | Run outputs, comparison instructions, and generated reports | [evaluation/results/README.md](evaluation/results/README.md), [docs/report.md](docs/report.md), [report.pdf](report.pdf) |
| Epic Specifications | Detailed requirements, AC, and DoD across Epics 1–4 | [docs/README.md](docs/README.md) |
