# Project landing page

A single static page built on the [Nerfies](https://github.com/nerfies/nerfies.github.io)
project-page template (CC BY-SA 4.0; the credit is in the footer and must stay).
`static/css/` holds the template's two stylesheets, unchanged.

## Publishing

GitHub Pages can only serve a branch's root or `/docs`, so this folder is published by
the workflow in `.github/workflows/pages.yml`. One-time setup: repository
Settings → Pages → Source: **GitHub Actions**. Every push to `main` that touches
`site/` redeploys it.

## Before submission

1. Rebuild the report and copy it with the live chart:
   `uv run python -m evaluation.build_report` then
   `uv run python -m evaluation.build_site --live-svg evaluation/results/comparison.svg`
2. Replace every `TODO(team)` in `index.html`: member names, live demo URL, embedded
   video, results. `build_site` prints a warning while any are left.
3. Open the published page and click every link.
