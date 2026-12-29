"""Run the Claude Code CLI and read its streaming JSON output."""

import json
import os
import subprocess
import threading
from collections.abc import Iterable, Iterator

TIMEOUT_SECONDS = 600

CLAUDE_CMD = [
    "claude",
    "--print",
    "--verbose",  # required by the CLI for stream-json output
    "--output-format", "stream-json",
    "--include-partial-messages",
]


class ClaudeError(RuntimeError):
    """The claude CLI failed or reported an error."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status  # HTTP status from the Claude API, if known


def run_claude(
    stdin: str, extra_args: Iterable[str] = (), cwd: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> Iterator[dict]:
    """Run the CLI once, yielding its JSON messages; the last is the result.

    Raises ClaudeError if the run fails. Closing the generator stops the CLI.
    """
    with subprocess.Popen(
        [*CLAUDE_CMD, *extra_args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=cwd,
        env={**os.environ, **(extra_env or {})},
    ) as proc:
        # Don't let a hung CLI process live forever.
        watchdog = threading.Timer(TIMEOUT_SECONDS, proc.kill)
        watchdog.daemon = True
        watchdog.start()
        finished = False
        result = None
        try:
            # Sent over stdin so questions starting with "-" aren't read as flags.
            try:
                proc.stdin.write(stdin)
                proc.stdin.close()
            except BrokenPipeError:
                pass  # claude exited early; reported below

            for line in proc.stdout:
                if not line.strip():
                    continue
                message = json.loads(line)
                if message["type"] == "result":
                    result = message
                else:
                    yield message
            finished = True
        finally:
            watchdog.cancel()
            if not finished:  # the caller stopped early or something failed
                proc.terminate()

    if result is None:
        raise ClaudeError(f"claude exited with code {proc.returncode} and no result")
    if result.get("is_error"):
        raise ClaudeError(
            result.get("result") or result.get("subtype", "unknown error"),
            result.get("api_error_status"),
        )
    yield result


def text_delta(message: dict) -> str:
    """Return the answer text carried by a CLI message, or an empty string."""
    if message["type"] == "stream_event":
        delta = message["event"].get("delta", {})
        if delta.get("type") == "text_delta":
            return delta["text"]
    return ""
