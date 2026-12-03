# HW-app working rules

## Workflow: one issue at a time

Work comes from GitHub issues on the project board
(https://github.com/users/binuamainjoe-collab/projects/2). Repo:
`binuamainjoe-collab/HW-app`. The audit in `docs/AUDIT-2026-11-16.md` is the
source of the first issues; each issue title starts with its audit id, e.g. `[B1]`.

Columns: **Backlog** (not picked) → **Todo** (picked, next) → **In Progress** → **Done**.

The loop, one issue per pass:

1. Pick one issue (the user names it, or ask which). Move its card to **In Progress**.
2. Branch from `main`: `issue-<number>-<short-name>`.
3. Do only that issue. Anything else you notice becomes a new issue, not part of this change.
4. Run the relevant checks (see `.claude/skills/hw-check/SKILL.md`).
5. Commit, push the branch, open a PR whose body says `Closes #<number>`.
6. Stop. Merging is the user's call. Merging closes the issue and moves the card to **Done**.

Move cards with `gh project item-edit` (project number 2, owner `binuamainjoe-collab`).
Never work two issues in one branch.
