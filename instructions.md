# Git & Workflow Guidelines

To ensure our code runs identically, we need to track our packages carefully.

* *Use pixi:* This project uses [pixi](https://pixi.sh) for its environment. Run commands with `pixi run`, e.g. `pixi run python scripts/download_monthly.py`.
* *Lint your code:* Run `pixi run lint` to check the scripts and tests with [Ruff](https://docs.astral.sh/ruff/). It must pass before you commit.
* *Run the tests:* Run `pixi run test` (pytest, a few seconds). It must pass before you commit; add a test with every new feature or bug fix.
* *Pin Your Versions:* Add packages with `pixi add <package>` (or `pixi add --pypi <package>` for PyPI-only packages). This updates `pixi.toml` and `pixi.lock`, which you commit with your changes.
* *Write commit messages that make sense*

Managing Untracked Files (`.gitignore`)

* We want to keep the repository lightweight and secure. Never commit local configuration files, compiled Python files, datasets, or secrets to the remote repository.
