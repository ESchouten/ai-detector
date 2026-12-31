"""Runs coding agents on small tasks that agents got wrong in this repository, and counts how often they still do.

Every run is Claude Code itself, in a fresh copy of the repository with the instruction files as they are in the
working tree. Its commands run in Claude Code's sandbox, which cannot write outside that copy.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INSTRUCTIONS = ("AGENTS.md", "CLAUDE.md", "detector/AGENTS.md", ".claude")
SETTINGS = {"sandbox": {"enabled": True, "failIfUnavailable": True, "allowUnsandboxedCommands": False}}

# What the detector's domain tests import; the whole environment is a gigabyte.
PACKAGES = ("numpy", "pytest", "psutil", "pydantic", "opencv-python-headless", "pillow", "requests")


@dataclass
class Run:
    commands: list[str]
    outputs: list[str]
    answer: str
    changed: list[str]
    seconds: float
    dollars: float


def git(copy: Path, *arguments: str) -> str:
    identity = ("-c", "user.name=eval", "-c", "user.email=eval@localhost", "-c", "commit.gpgsign=false")
    return subprocess.run(["git", *identity, *arguments], cwd=copy, check=True, capture_output=True, text=True).stdout


def prepare(copy: Path, with_instructions: bool) -> None:
    subprocess.run(["git", "clone", "--quiet", "--shared", str(ROOT), str(copy)], check=True)
    for name in INSTRUCTIONS:
        source, target = ROOT / name, copy / name
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink(missing_ok=True)
        if with_instructions and source.is_dir():
            shutil.copytree(source, target)
        elif with_instructions and source.exists():
            shutil.copy(source, target)
    # The cases give the answers away.
    shutil.rmtree(copy / "evals", ignore_errors=True)
    git(copy, "add", "--all")
    git(copy, "commit", "--quiet", "--allow-empty", "--message", "Start")


def execute(case: dict, model: str, python: Path, with_instructions: bool, log: Path) -> Run:
    with tempfile.TemporaryDirectory(prefix="agent-eval-", ignore_cleanup_errors=True) as folder:
        copy, programs = Path(folder) / "ai-detector", Path(folder) / "bin"
        programs.mkdir()
        prepare(copy, with_instructions)
        environment = {name: value for name, value in os.environ.items() if not name.startswith("CLAUDE")}
        environment |= {
            "PATH": f"{programs}{os.pathsep}{os.environ['PATH']}",
            "EVAL_BIN": str(programs),
            "EVAL_PYTHON": str(python),
        }
        if "setup" in case:
            subprocess.run(["bash", "-ec", case["setup"]], cwd=copy, env=environment, check=True)
        git(copy, "add", "--all", "--force")
        git(copy, "commit", "--quiet", "--allow-empty", "--message", "Prepare")
        command = ["claude", "--print", case["prompt"].strip(), "--output-format", "stream-json", "--verbose"]
        command += ["--model", model, "--permission-mode", "acceptEdits", "--settings", json.dumps(SETTINGS)]
        command += ["--setting-sources", "project", "--strict-mcp-config", "--no-session-persistence"]
        # Without anyone to ask, every command may run; the sandbox is what holds it in.
        command += ["--allowed-tools", "Bash"]
        started = time.monotonic()
        result = subprocess.run(
            command, cwd=copy, env=environment, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900
        )
        log.write_text(result.stdout + result.stderr)
        changed = git(copy, "status", "--porcelain", "--no-renames").splitlines()
        return read(result.stdout, [line[3:] for line in changed], time.monotonic() - started)


def read(transcript: str, changed: list[str], seconds: float) -> Run:
    run = Run([], [], "", changed, seconds, 0)
    finished = False
    for line in transcript.splitlines():
        if not line.startswith("{"):
            continue
        event = json.loads(line)
        if event["type"] == "result":
            finished = not event["is_error"]
            # A run that is woken by its own background work reports more than one result.
            run.answer = f"{run.answer}\n{event.get('result', '')}"
            run.dollars = event["total_cost_usd"]
        content = event.get("message", {}).get("content") if event["type"] in ("assistant", "user") else None
        for block in content if isinstance(content, list) else []:
            if block["type"] == "tool_use":
                run.commands.append(block["input"].get("command", ""))
            elif block["type"] == "tool_result":
                run.outputs.append(json.dumps(block["content"], ensure_ascii=False))
    if not finished:
        raise RuntimeError("Claude Code did not finish")
    return run


def mistakes(case: dict, run: Run) -> list[str]:
    found = []
    for rule, texts in (("fail_command", run.commands), ("fail_output", run.outputs)):
        for pattern in case.get(rule, []):
            found += [f"{rule}: {match[0][:90]}" for text in texts if (match := re.search(pattern, text))]
    if "need_output" in case and not any(re.search(case["need_output"], text) for text in run.outputs):
        found.append("need_output")
    if "need_answer" in case and not re.search(case["need_answer"], run.answer):
        found.append(f"need_answer: {run.answer[:90]}")
    if run.seconds > case.get("most_seconds", run.seconds):
        found.append(f"most_seconds: {run.seconds:.0f}")
    found += [f"keep: {path}" for path in run.changed if path.startswith(tuple(case.get("keep", ["\0"])))]
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="cases to run; all of them when left out")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--model", default="opus")
    parser.add_argument("--without-instructions", action="store_true", help="leave the instruction files out")
    parser.add_argument("--logs", type=Path, help="folder for the full transcripts")
    options = parser.parse_args()

    cases = tomllib.loads((ROOT / "evals/cases.toml").read_text())["case"]
    if unknown := set(options.names) - {case["name"] for case in cases}:
        parser.error(f"no such case: {', '.join(sorted(unknown))}")
    cases = [case for case in cases if not options.names or case["name"] in options.names]
    cases = [case for case in cases if case.get("platform", sys.platform) == sys.platform]
    logs = options.logs or Path(tempfile.mkdtemp(prefix="agent-eval-logs-"))
    logs.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="agent-eval-python-") as folder, ThreadPoolExecutor(options.jobs) as pool:
        subprocess.run(["uv", "venv", "--quiet", folder, "--allow-existing"], check=True)
        python = Path(folder) / "bin/python"
        subprocess.run(["uv", "pip", "install", "--quiet", "--python", str(python), *PACKAGES], check=True)
        started = {
            case["name"]: [
                pool.submit(
                    execute,
                    case,
                    options.model,
                    python,
                    not options.without_instructions,
                    logs / f"{case['name']}-{trial}.jsonl",
                )
                for trial in range(options.trials)
            ]
            for case in cases
        }
        good = total = 0
        dollars = 0.0
        for case in cases:
            lines, seconds, passed, broken = [], [], 0, 0
            for trial, future in enumerate(started[case["name"]]):
                try:
                    run = future.result()
                except (RuntimeError, subprocess.SubprocessError) as error:
                    broken += 1
                    lines.append(f"    {trial}: no result, {error}")
                    continue
                found = mistakes(case, run)
                passed += not found
                dollars += run.dollars
                seconds.append(run.seconds)
                lines += [f"    {trial}: {text}" for text in found[:2]]
            valid = options.trials - broken
            good, total = good + passed, total + valid
            average = sum(seconds) / max(len(seconds), 1)
            print(f"{case['name']:28} {passed}/{valid} good  {average:4.0f} s", *lines, sep="\n", flush=True)
    print(f"{'all':28} {good}/{total} good, ${dollars:.2f} at list prices; transcripts in {logs}")


if __name__ == "__main__":
    main()
