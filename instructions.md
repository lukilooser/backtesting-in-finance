# Git & Workflow Guidelines

To ensure our code runs identically, we need to track our packages carefully.

* *Use a Virtual Environment:* Always work inside an isolated environment (e.g., `venv`, `uv`, `pixi`, `conda`) so system packages don't interfere.
* *Pin Your Versions:* Update the dependency list whenever you install a new package.
* *Write commit messages that make sense

Managing Untracked Files (`.gitignore`)

* We want to keep the repository lightweight and secure. Never commit local configuration files, compiled Python files, large datasets, or secrets to the remote repository.
