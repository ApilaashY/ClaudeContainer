#!/usr/bin/env python3
"""Ask the Claude Code CLI a question and stream its answer back.

Usage:
    python3 main.py "your question"
    echo "your question" | python3 main.py

For the HTTP API, run server.py instead.
"""

import sys

from claude_cli import ClaudeError, run_claude, text_delta


def main() -> int:
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    elif not sys.stdin.isatty():
        question = sys.stdin.read()
    else:
        question = ""
    if not question.strip():
        print('Usage: python3 main.py "your question"', file=sys.stderr)
        return 2

    usage: dict = {}
    try:
        for message in run_claude(question):
            if message["type"] == "result":
                usage = message.get("usage", {})
            else:
                print(text_delta(message), end="", flush=True)
    except FileNotFoundError:
        print("claude CLI not found on PATH.", file=sys.stderr)
        return 1
    except ClaudeError as error:
        print(f"\nError: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130

    print()
    print(f"[output tokens: {usage.get('output_tokens')}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
