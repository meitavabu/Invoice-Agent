# Project Submission Site

Static submission website for [Task 4.5](../docs/epic-4-evaluation/05-site.md), served from `site/` with zero external CDN dependencies.

## Regenerating Static Assets

Build `site/assets/report.pdf` (copied from [report.pdf](../report.pdf)) and `site/assets/comparison-offline.svg` using [build_site.py](../evaluation/build_site.py):

```sh
uv run python -m evaluation.build_site
```

Once live Groq evaluation runs produce `evaluation/results/comparison.svg`, pass `--live-svg evaluation/results/comparison.svg` and update [index.html](index.html) to reference the live chart and selected model.

## Local Preview

```sh
uv run python -m http.server -d site 8000
```

Open `http://localhost:8000` in a private browser window to verify layout, SVG chart rendering, and PDF download.

## Publishing via GitHub Pages

After Epic 1–4 PRs merge to `main` and Task 3.5 / 4.3 links and metrics are populated:

1. In GitHub repository **Settings → Pages**, set **Source** to **Deploy from a branch** (`main`, `/site` or configure a GitHub Pages workflow on `main` from an account with `workflow` scope).
2. Verify the live GitHub Pages URL, hosted Streamlit demo link, embedded 3–5 minute video, and `assets/report.pdf` download in an incognito/private browser window.
