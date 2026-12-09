---
name: fix-pr-review
description: Fetch review comments on a GitHub pull request by PR ID, fix each actionable comment with one commit per comment, reply to each comment on GitHub, push the branch, and re-request review. Activate for "fix-pr-review <id>", "/fix-pr-review <id>", or "fix review comments on PR <id>". Write all commits, replies, and explanations in English only.
---

# Fix PR review comments one commit at a time

Fetch review comments on a GitHub pull request by PR ID, resolve each actionable comment in its own dedicated commit, reply to each comment on GitHub, push the branch, and re-request review.

## Language and safety rules

- Write all commit messages, code comments, docstrings, GitHub replies, and final explanations in English only.
- Never leak secrets or `.env` values, never commit unrelated files, and never force-push unless the user explicitly asks for it.
- Preserve existing repository specs, contracts, and fixtures unless a review comment specifically requires changing them.

## Fetch PR and unresolved review comments

1. Validate the PR ID, check `gh auth status`, and run `git fetch origin --prune`.
2. Inspect PR metadata:
   `gh pr view <id> --json number,title,baseRefName,headRefName,headRefOid,author,reviews,reviewRequests`
3. Fetch inline review comments, top-level reviews, and review thread resolution state:
   - `gh api repos/{owner}/{repo}/pulls/<id>/comments --paginate`
   - `gh api repos/{owner}/{repo}/pulls/<id>/reviews --paginate`
   - Query GraphQL `reviewThreads` (`isResolved`, `isOutdated`, `comments`) to filter out already resolved or outdated threads.
4. Collect all unresolved, actionable comments and the reviewer logins (excluding the PR author). If there are no unresolved review comments, report that clearly and stop.

## Prepare branch or worktree

1. Check out the PR's `headRefName` (if the current working tree is dirty or on a different branch, create an isolated git worktree from `origin/<headRefName>`).
2. Fast-forward pull the branch (`git pull --ff-only origin <headRefName>`).
3. Sync dependencies (`uv sync --locked` when `uv.lock` exists, otherwise `uv sync`).

## Fix one comment per commit

Process each unresolved comment individually, in order:
1. Read the referenced file, surrounding code, and relevant contract/spec (`AGENTS.md`, `contracts/contract.py`, matching `docs/epic-*/*.md`).
2. Verify whether the comment is valid:
   - If valid: apply the minimal, targeted fix (and add or update unit tests when appropriate).
   - If outdated, already fixed, or conflicting with the contract/spec: skip editing code and prepare a concise, evidence-backed reply explaining why.
3. Run verification checks before committing:
   - `uv run python -m contracts.verify`
   - `uv run python -m unittest discover -s tests`
4. When code/test changes were made for this comment, stage only the files for that single fix and create **one dedicated English commit** for that comment (for example, `fix(pr-<id>): <short summary>`). Record the resulting short commit SHA (`git rev-parse --short HEAD`).

## Push, reply to each comment, and re-request review

1. Run final regression checks (`uv run python -m contracts.verify` and `uv run python -m unittest discover -s tests`) and verify `git status` is clean.
2. Push the branch:
   `git push origin <headRefName>`
3. Reply to every addressed comment on GitHub:
   - For each inline review comment thread, post a reply to the root comment ID:
     `gh api repos/{owner}/{repo}/pulls/<id>/comments/<root_comment_id>/replies --method POST -f body="Fixed in <short_sha>: <concise summary>."` (or explain briefly why no code change was needed).
   - For top-level review body comments without an inline thread, post a concise PR comment referencing the commit SHA(s) via `gh pr comment <id> --body "..."`.
4. Re-request review from the reviewer(s) who left feedback (excluding the PR author):
   - `gh pr edit <id> --add-reviewer <logins>` (or `gh api repos/{owner}/{repo}/pulls/<id>/requested_reviewers --method POST -f "reviewers[]=<login>"`).
   - If GitHub rejects re-requesting review (for example, on a self-authored comment or due to permissions), report that explicitly.

## Report

Return:
- PR URL and pushed `headRefName`.
- Per-comment summary table or list: comment ID / `path:line`, action taken, commit SHA (or reason not changed), and reply status.
- Final `contracts.verify` and `unittest` results.
- Re-requested reviewer(s) and current CI check status (`gh pr checks <id>`).
