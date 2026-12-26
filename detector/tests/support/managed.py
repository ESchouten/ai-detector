"""Run a detector as the application does."""

import json
import os
import subprocess


def run_managed(command, said=(), **options) -> subprocess.CompletedProcess[str]:
    """Run it to its own end: the application has said what it has to say, and
    stays connected all the while."""
    commands, application = os.pipe()
    try:
        for message in said:
            os.write(application, json.dumps(message).encode() + b"\n")
        return subprocess.run(
            [*command, "--managed"],
            stdin=commands,
            capture_output=True,
            text=True,
            **options,
        )
    finally:
        os.close(commands)
        os.close(application)


def messages(output: str, kind: str = "status") -> list[dict]:
    """The messages of a kind, of an output that has only messages."""
    sent = map(json.loads, output.splitlines())
    return [message for message in sent if message["type"] == kind]
