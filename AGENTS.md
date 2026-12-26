# Working here as a coding agent

[CONTRIBUTING.md](CONTRIBUTING.md) says what lives where and which checks belong to each part; [detector/AGENTS.md](detector/AGENTS.md) has the engineering rules of the detector. Below is what agents kept getting wrong or losing time on. [evals/](evals/README.md) measures the main points; run it after changing them.

## Waiting

- Never wait a guessed time with `sleep 60; tail run.log`. Start long work as a background task and go on with something else until the notice that it ended.
- For work that something else started, wait in the background until its process is gone: `while pgrep -f 'replay.py barn' > /dev/null; do sleep 2; done; tail run.log`. Wait for a line in its log only when you have seen in its script or an earlier log that it prints that line, and set a limit: a guessed line may never come. Stop every watch that you no longer need.
- Send commands that do not need each other's result in one turn.
- While changing the detector, run the tests of the part you changed. Run the whole suite once at the end, as the [development checks](detector/README.md#development-checks) do.

## Commands

- The detector's Python is `detector/.venv/bin/python`. The system's `python3` has no NumPy, OpenCV or PyTorch.
- `detector/pyproject.toml` pins one version of uv, and any other version refuses to run in `detector/`. When `uv --version` differs from `required-version`, write `uvx uv@<required-version>` for `uv`: `uvx uv@<required-version> run --no-sync pytest`. Do not change the pin.
- A new copy or worktree has no `detector/.venv` or `web/node_modules`. Make them with the two commands under [Local setup](CONTRIBUTING.md#local-setup). An environment borrowed from another copy imports that copy's code.
- macOS runs commands in zsh, which stops at a pattern that matches no file. Quote every pattern that is not meant for the shell (`--include='*.py'`), and list files that may not exist with `find` or `git ls-files`.

## Changes

- Leave `web/src/lib/components/ui` as published by shadcn-svelte, unused components included. Change the look where a component is used or in `web/src/routes/layout.css`.
- Write documents and comments in English, and text on the screen for a farmer, not a programmer.
