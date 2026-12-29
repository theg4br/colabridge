# Project Working Rules

When in doubt, stop and ask the user.

## Branches and Merging

- Never work directly on `main` or `dev`.
- Start each task on its own branch created from `dev`:
  - `feature/<short-descriptive-name>` for new features
  - `fix/<short-descriptive-name>` for bug fixes
  - `docs/<short-descriptive-name>` or `chore/<short-descriptive-name>` for docs/maintenance
- A task is complete only when all of the following are true:
  - The code works as specified.
  - Relevant tests are written and passing.
  - The related documentation is updated (when behavior, scope, or design changes).
- When a task is complete, push its branch to `origin`, open a pull request targeting `dev`, and merge it yourself once all checks and tests pass.
- When merging into `dev`, always use a merge commit (`--no-ff`). Do not squash or rebase.
- If a merge conflict occurs, stop and ask the user. Do not resolve it on your own.
- If the Git repository or the `dev` branch does not exist, ask the user before initializing the repository or creating the branch.

## Commits

- Break work into small, logical micro-commits. Each commit should do one thing and leave the project in a working state.
- Use Conventional Commits for messages (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`).
- Make commits yourself on the feature branch; do not wait for approval between commits.
- Push completed branches to `origin` for their pull requests, and push initial `main`/`dev` setup commits when bootstrapping a new remote.
- Use the existing configured Git author and committer identity from local `git config`. Never change it or substitute another identity (or add unauthorized co-authors). Verify the configured identity before pushing to a public repository.

## Forbidden Git Operations

Never run the following without explicit permission from the user:

- `git push --force` (in any form, including `--force-with-lease`)
- `git reset --hard`
- `git rebase` on any branch that has been shared or merged
- Deleting branches
- Rewriting history (`git commit --amend` on pushed/merged commits, `git filter-branch`, etc.)
- Committing secrets, API keys, credentials, or `.env` files

## Testing

- Write tests for each feature alongside the code.
- Run the relevant tests before opening a PR and before merging into `dev`. Do not merge if tests fail, and never delete or skip tests just to make them pass.

## Planning and Documentation

- Divide the project into phases and document each phase in a descriptively named file under `docs/phases/<phase>/`.
- Divide the work into features and document each feature in a descriptively named file under `docs/features/<feature>/`.
- Name files by their contents (for example `overview.md`, `api-design.md`, `decisions.md`). Never name every file the same thing.
- Write project documentation in English by default. Use Arabic when the user requests it.
- Update the relevant phase or feature documentation when a change affects behavior, scope, or design. Minor internal changes (renames, formatting, small refactors) do not require a docs update.

## Communication and Decisions

- Always follow established industry and language/framework best practices for code quality, architecture, security, testing, and documentation.
- Ask the user before deciding anything about project requirements or behavior.
- For small technical details that do not affect requirements or behavior (variable names, internal structure, formatting), choose the best practice yourself and mention the choice in the commit message or the feature doc.
- If information is missing or something is unclear in a way that affects requirements, ask the user before implementing.
- If two rules seem to conflict, stop and ask the user.
