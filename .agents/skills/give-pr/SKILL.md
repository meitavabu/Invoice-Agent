---
name: give-pr
description: Review a GitHub pull request by PR ID and post concise, authentic inline review comments on the exact lines that need changes. Activate for "give-pr <id>", "/give-pr <id>", or "review PR <id>". Write all review comments and replies in English only.
---

# Give an authentic inline PR review

Review a GitHub pull request given its PR ID and post concise, actionable inline comments directly on the lines that need changes.

## Language and review style

- Write all review bodies, inline comments, and final responses in English only.
- Be authentic, direct, and concise. Sound like an experienced teammate doing a real code review.
- Comment only on actual lines that need changes: correctness bugs, contract/schema mismatches, missing edge cases or error handling, secret/security risks, broken or missing tests, acceptance-criteria gaps, or genuinely fragile/unclear code.
- Skip filler praise, generic style nitpicks, and duplicate comments on threads that are already open.

## Inspect the PR

1. Validate the PR ID and check authentication (`gh auth status`) and remotes (`git fetch origin --prune`).
2. Read PR metadata and context:
   `gh pr view <id> --json number,title,body,baseRefName,headRefName,headRefOid,author,files,reviews,comments`
3. Inspect the diff and existing inline threads so you do not duplicate existing feedback:
   - `gh pr diff <id>`
   - `gh api repos/{owner}/{repo}/pulls/<id>/comments --paginate`
4. Read the full changed files (or `git show <headRefOid>:<path>`) alongside relevant repository specs and contracts (`AGENTS.md`, `contracts/contract.py`, and any matching `docs/epic-*/*.md`) to verify behavior, DTOs, and acceptance criteria. If CI checks exist, inspect `gh pr checks <id>`.

## Draft targeted inline comments

For every genuine issue found in the diff:
- Identify the exact file `path`, the 1-based target line number `line` on the right side of the diff (`side: "RIGHT"`), and confirm that `line` falls inside a diff hunk in `gh pr diff <id>`.
- Write 1-3 direct sentences stating:
  1. What is wrong or risky on that line.
  2. Why it matters (contract, bug, edge case, or spec requirement).
  3. The concrete change needed.

## Submit a single batched GitHub review

1. Write a JSON payload to a temporary file outside the repository containing:
   - `commit_id`: the PR's `headRefOid`
   - `body`: a brief 1-3 sentence overall assessment (or empty/short summary if inline comments cover everything)
   - `event`:
     - `REQUEST_CHANGES` when there are blocking issues (note: GitHub disallows `REQUEST_CHANGES` and `APPROVE` on your own PR; use `COMMENT` when reviewing your own PR)
     - `COMMENT` for non-blocking suggestions or self-reviews
     - `APPROVE` only when no changes are needed
   - `comments`: `[{"path": "<file>", "line": <int>, "side": "RIGHT", "body": "<concise comment>"}]`
2. Post the review in one batch:
   `gh api repos/{owner}/{repo}/pulls/<id>/reviews --method POST --input <payload_file>`
3. If an inline line is rejected by GitHub because it sits outside a hunk, adjust to the nearest changed line in the hunk (or move the note into the review `body` if no diff line applies) and re-submit cleanly.

## Report

Return:
- PR URL and review event submitted (`APPROVE`, `COMMENT`, or `REQUEST_CHANGES`).
- Concise list of posted inline comments (`path:line` and one-line summary), or confirmation that the PR is clean.
