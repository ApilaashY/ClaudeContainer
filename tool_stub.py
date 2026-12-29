#!/usr/bin/env python3
"""MCP server that shows the API client's tools to the claude CLI but never runs them.

Started by the CLI, not by hand: tool_stub.py <file with a JSON list of MCP tools>.
server.py reads Claude's tool calls from the CLI output and returns them to the client.
"""

import json
import sys


def main():
    with open(sys.argv[1], encoding="utf-8") as file:
        tools = json.load(file)
    for line in sys.stdin:
        message = json.loads(line)
        if "id" not in message or "method" not in message:
            continue  # a notification: no reply expected
        reply = {"jsonrpc": "2.0", "id": message["id"]}
        method = message["method"]
        if method == "initialize":
            reply["result"] = {
                "protocolVersion": message["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "client-tools", "version": "1.0.0"},
            }
        elif method == "tools/list":
            reply["result"] = {"tools": tools}
        elif method == "ping":
            reply["result"] = {}
        else:
            reply["error"] = {"code": -32601, "message": f"{method} is not available."}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
