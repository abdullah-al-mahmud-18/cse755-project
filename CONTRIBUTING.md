# Contributing

The instructor reads our version history, so it has to show real,
incremental work by every member. Please follow these rules.

## Workflow

1. Update `main`: `git switch main && git pull`.
2. Create one branch per task, named after the change:
   `feat/data-pipeline`, `feat/kl-loss`, `test/kl-zero`, `docs/derivation`, ...
3. Commit small and often (see below), then push the branch.
4. Open a pull request into `main`.
5. **The other member reviews it** before it is merged. Leave real comments
   when something is unclear; approving without reading does not count.
6. Merge with a normal merge commit, then delete the branch.

## Commit messages

- Say what changed and, if not obvious, why:
  `Add closed-form KL term and unit test`, not `update`, `fix` or `final`.
- Commit under **your own** GitHub account.
- For pair work, add a trailer on its own line at the end of the message:

  ```
  Co-authored-by: Name <email-or-github-noreply-address>
  ```

- Don't save everything for one big commit before the deadline. That is
  treated as a red flag.

## Never

- Force-push to `main`, rewrite its history, or squash the whole project.
- Delete and recreate the repository.
- Commit the dataset, model checkpoints, videos or other large files
  (`data/`, `checkpoints/`, `*.pt`, ... are already in `.gitignore`).
- Commit code you can't explain line by line. Either of us may be asked
  about any file.

## Before opening a pull request

- `uv sync` succeeds, and `uv run python -m unittest discover -s tests -v` passes.
- Any new hyperparameter is read from a config file in `configs/`, not
  hard-coded.
- If you used an AI tool, add a row to the AI usage statement in `README.md`
  (tool, purpose, files, what you checked or changed).
- Any run you did, including failed ones, is recorded in the run log.
