#!/usr/bin/env python3
"""Ask the Claude Code CLI a question and stream its output tokens back.

Usage:
    python3 main.py "your question"
    echo "your question" | python3 main.py
"""

import json
import subprocess
import sys
from collections.abc import Iterator

CLAUDE_CMD = [
    "claude",
    "--print",
    "--verbose",  # required by the CLI for stream-json output
    "--output-format", "stream-json",
    "--include-partial-messages",
]


class ClaudeError(RuntimeError):
    """The claude CLI failed or reported an error."""


def stream_claude(question: str, usage: dict | None = None) -> Iterator[str]:
    """Yield Claude's text output chunk by chunk as it is generated.

    If a dict is passed as `usage`, it is filled with the token counts at the end.
    """
    with subprocess.Popen(
        CLAUDE_CMD,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ) as proc:
        finished = False
        try:
            # Sent over stdin so questions starting with "-" aren't read as flags.
            try:
                proc.stdin.write(question)
                proc.stdin.close()
            except BrokenPipeError:
                pass  # claude exited early; reported below

            result = None
            for line in proc.stdout:
                if not line.strip():
                    continue
                message = json.loads(line)
                if message["type"] == "stream_event":
                    delta = message["event"].get("delta", {})
                    if delta.get("type") == "text_delta":
                        yield delta["text"]
                elif message["type"] == "result":
                    result = message
            finished = True
        finally:
            if not finished:  # the caller stopped early or something failed
                proc.terminate()

    if result is None:
        raise ClaudeError(f"claude exited with code {proc.returncode} and no result")
    if result.get("is_error"):
        raise ClaudeError(result.get("result") or result.get("subtype", "unknown error"))
    if usage is not None:
        usage.update(result.get("usage", {}))


def ask_claude(question: str) -> str:
    """Return Claude's complete text output as one string."""
    return "".join(stream_claude(question))


question = "What is your name"

usage: dict = {}
try:
    for chunk in stream_claude(question, usage):
        print(chunk, end="", flush=True)
except FileNotFoundError:
    print("claude CLI not found on PATH.", file=sys.stderr)
    sys.exit(1)
except ClaudeError as error:
    print(f"\nError: {error}", file=sys.stderr)
    sys.exit(1)
except KeyboardInterrupt:
    sys.exit(130)
    
print()
print(f"[output tokens: {usage.get('output_tokens')}]", file=sys.stderr)
sys.exit(0)
