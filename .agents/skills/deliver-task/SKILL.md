---
name: deliver-task
description: Deliver one invoice-agent project task from its numbered epic spec through a smoke-tested GitHub pull request. Activate for "Epic X Task Y", "deliver task X.Y", or "/deliver-task epic X task Y". Explain outcomes and write all artifacts in English only.
---

# Deliver one numbered task

The student invoking this workflow requests one task branch, implementation, smoke testing, push and a PR under their own GitHub identity. Finish at a reviewable PR. A different team member reviews and approves the merge.

## Language and formatting rule

Use English only for everything you write: PR titles, PR descriptions, commit messages, code comments, docstrings, new runtime strings/messages, and all explanations or replies to the student. Preserve existing repository spec/contract files or shared JSON fixtures as-is unless the task explicitly edits them.

## Resolve the work

1. From the repository root read `AGENTS.md`, `docs/README.md` and the single matching `docs/epic-X-*/YY-*.md` (`YY` is zero-padded). Read relevant contracts, fixtures and the task issue if present. Use issue IDs for links only after verifying them. Resolve a missing/ambiguous task before editing.
2. Extract acceptance criteria (AC), definition of done (DoD), actual required inputs and a concrete observable smoke outcome. Draft a short implementation plan in the conversation. Check actual source before assuming anything described as a future deliverable exists. Task numbering alone never establishes a dependency.
3. Inspect `git status`, remote URL, authenticated GitHub identity, remote task branches and existing open/merged PRs for the exact task. Before starting work, fetch and safely pull all branches from `origin`: run `git fetch --all --prune` to refresh remote refs and prune deleted branches, then sync every `origin/<branch>` (excluding `origin/HEAD`) by creating missing local tracking branches (`git branch --track <branch> origin/<branch>`), fast-forwarding non-checked-out local branches (`git fetch origin <branch>:<branch>`), and fast-forward pulling the currently checked-out branch when clean (`git pull --ff-only origin <branch>`). Never overwrite or discard uncommitted local edits or diverged local commits; preserve them and report any divergence. Use GitHub CLI or the authenticated GitHub integration. Preserve unrelated edits. Reuse the student's existing branch/PR for a retry. If someone else owns an active implementation of the same task, report the collision. If the task has already landed and its AC still pass, return that evidence and merged PR.

## Select the branch and PR base

Determine hard dependencies from explicit issue/spec links and the code needed to implement or verify the AC. A fixture is sufficient if the spec explicitly allows it for that AC. Inspect both the default integration branch (`main` in this project) and exact parent PR status, base, head repo, head ref and contents. Use upstream repository refs, not stale local `main`. A squash merge can invalidate an ancestry-only test: check the merged PR's target and actual content on `origin/main`.

| Remote evidence | Action |
|---|---|
| All required inputs exist on `origin/main` | Start at `origin/main`; PR base `main`. |
| Required inputs exist only on one open same-repo task PR | Fetch its current head. Start at that head; PR base is the parent branch; link the parent PR. |
| An open branch contains all required parents in one stack | Verify their inputs are in that head; choose the deepest required branch. |
| Several independent unmerged parents, missing implementation, fork-only base, conflicting evidence or closed-unmerged parent | Do independent work supported by the spec; if still blocked, name the exact missing input and the PRs that need resolution. Never arbitrarily combine other students' branches. |

Always check `.githooks/pre-push` and `.github/workflows/branch-rules.yml` (if present) and checkout a branch matching the repository's allowed branch template:
`^(feat/|fix/)?epic-[0-9]-task-[0-9]{1,2}-[a-z0-9]+(-[a-z0-9]+)*$`
Use `feat/epic-X-task-Y-short-slug` (or `fix/epic-X-task-Y-short-slug` for bug/rule fixes, in lowercase kebab-case). Never use a branch name outside the allowed template. Create an isolated worktree from the chosen remote ref when the working copy has changes or parallel work. Example for a new branch: `git worktree add -b "$branch" "$worktree" "origin/$base"`. Never write to the parent branch, `main`, or another student's worktree. Recheck base immediately before creating/updating the PR. If the parent landed meanwhile, target `main` and verify the child diff contains only this task. After a squash merge with inherited commits, preserve the old head, create a new child branch from updated `main` and cherry-pick only identified child commits if needed. Rerun verification and publish the clean child PR, cross-linking the earlier PR if one exists. Preserve others' history. On subsequent invocations inspect both child PRs before resuming. Avoid force pushes, auto-merges and duplicate PRs.

## Implement and verify

Work against Python 3.13, `uv` and the existing DTOs. Run `uv sync --locked` when `uv.lock` exists, otherwise `uv sync`. If available, apply Superpowers `using-git-worktrees` for isolation, `test-driven-development` for a behavior change, `systematic-debugging` for a failure and `verification-before-completion` before reporting. Use their installed instructions. When unavailable use the steps here. Implement only the requested task, including the specific tests its spec requires. Keep all code comments, docstrings, commit messages, and new user-facing/error strings in English only.

Exercise the normal entry point at the widest boundary the task owns. Record the command or UI steps, input, expected and observed output, and exit result. Run assertions on actual business output. Use synthetic fixtures, fresh sessions and temporary decision storage. Prefer one normal path and one material failure/edge case. Examples:

- Data/tools: generate/load real files in a temporary directory, call the implemented public tool, verify that `INV-2` (or its generated equivalent) reports billed 100 versus received 80. Check missing invoice versus missing purchase order.
- Agent: send a question via `App.chat`. Verify tool trace, numeric answer and zero writes before confirmation. Use a deterministic model double for offline smoke; for a live-model acceptance criterion also run `uv run python -m agent.check_models` with the configured credential.
- UI: open the running app, select the fixture invoice, inspect the displayed gap, propose a hold and confirm. Check the resulting row and duplicate-click behavior when in scope. Label fixture-backed versus live flows.
- Evaluation: run the evaluator on a known passing and deliberately failing case; assert both outcomes and inspect saved results. For a report/site task open the actual artifact, verify links, and trace one reported number to its source.
- Run `uv run python -m contracts.verify` and `uv run python -m unittest discover -s tests` as regression checks. If only a component exists, exercise its actual boundary and label the wider integration as pending. Never claim a fixture or mock is evidence for a live requirement. On failure diagnose, fix within scope and rerun. With a genuine external blocker, preserve work and open a clearly labeled draft if push is available.

## Publish and hand off

Review the full diff against the selected base, stage only intended files, exclude keys/local state and create meaningful English commits under the student's configured identity. Push the task branch using `git push -u origin "$branch"`. Find an existing PR for this head and base before creating one. Use `gh pr create --base "$base" --head "$branch" --title "$title" --body-file "$body_file"` (add `--draft` for an unmet DoD), or the equivalent authenticated integration. Write the body to a temporary file outside the repo. For a stacked PR explicitly say that its parent must merge first. Never merge the child into the parent as a shortcut. Include retargeting instructions and handle them when next invoked after parent merge.

Write the PR title, PR description, and final user response in English only: task and spec link; what changed and why; base and parent PR; each AC and its evidence; exact smoke commands/steps and actual results; checks pending or skipped and why; how a teammate can reproduce. Check the resulting URL, base, head and CI when available. Correct task-related CI failures. Report pending CI explicitly. Return the PR URL, base, one-line smoke result and any remaining human review/real-environment step. If authentication or permission blocks publication, report the saved branch and specific failed operation. Never report an unpublished PR as created.
