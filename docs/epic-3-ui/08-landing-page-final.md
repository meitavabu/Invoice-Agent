# 3.8 · Final landing page and README links

Epic 3 · UI & Demo · Owner: Team Member 3.

## Scope

Replace every `TODO(team)` placeholder in `site/index.html` with the team's final facts, live Cloudflare Workers AI comparison results, embedded demo video, and live app links; copy `evaluation/results/comparison.svg` into `site/assets/`; update `tests/test_site.py` for the Cloudflare models; and add the public Landing Page and Live Demo links at the top of `README.md`.

**Expected output and location:** `site/index.html`, `site/assets/comparison.svg`, `tests/test_site.py`, `README.md`, `docs/epic-3-ui/08-landing-page-final.md`, `docs/epic-3-ui/README.md`.

## What changed

- Populated `site/index.html` with the four team member names, live Streamlit app URL (top button and `#demo` section), embedded YouTube demo video (`LVwj98NTSWE`), Cloudflare Workers AI models bullet, and the live model comparison table, `assets/comparison.svg`, chosen model (`@cf/google/gemma-4-26b-a4b-it`), and narrow 95% Wilson CI overlap (`[79.7%, 80.9%]`), keeping the Nerfies / CC BY-SA 4.0 footer intact and removing every `TODO(team)` marker.
- Copied `evaluation/results/comparison.svg` into `site/assets/comparison.svg` via `evaluation.build_site --live-svg evaluation/results/comparison.svg`.
- Updated `tests/test_site.py` to forbid `openai/gpt-oss-120b` (alongside `Groq` and `33/33`) instead of the stale `gpt-oss` substring, and to assert both `@cf/google/gemma-4-26b-a4b-it` and `@cf/openai/gpt-oss-20b` appear in `site/index.html`.
- Added the public Landing Page and Live Demo links at the top of `README.md` while keeping the existing report, contract, evaluation, and Cloudflare setup sections unchanged.

## Acceptance criteria (AC)

- [x] Zero `TODO(team)` placeholders remain in `site/index.html` and `evaluation.build_site --live-svg evaluation/results/comparison.svg` finishes with zero warnings and zero broken links.
- [x] `site/index.html` contains the four team member names, the live Streamlit app URL (top button and `#demo` section), the embedded YouTube video (`LVwj98NTSWE`), the Cloudflare Workers AI note, the full comparison table + `assets/comparison.svg` + narrow Wilson CI overlap (`[79.7%, 80.9%]`) for `@cf/google/gemma-4-26b-a4b-it` vs `@cf/openai/gpt-oss-20b`, and the Nerfies / CC BY-SA 4.0 footer.
- [x] `tests/test_site.py` forbids `openai/gpt-oss-120b` (plus `Groq` and `33/33`) and asserts both `@cf/google/gemma-4-26b-a4b-it` and `@cf/openai/gpt-oss-20b` appear in `site/index.html`.
- [x] `README.md` lists the Landing Page and Live Demo URLs at the top while preserving the existing report, contract, evaluation, and Cloudflare setup sections.

## Definition of done (DoD)

- [x] `contracts.verify` and the full unittest suite pass with zero skipped tests.
- [ ] GitHub Pages deployment verified live after merge.
- [ ] The PR documents how each AC was verified and meets the [shared definition of done](../README.md#dod).
