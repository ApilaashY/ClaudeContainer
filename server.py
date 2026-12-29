#!/usr/bin/env python3
"""OpenAI-compatible REST API backed by the Claude Code CLI.

    GET    /v1/models, /v1/models/{model}
    POST   /v1/chat/completions
    POST   /v1/responses
    GET    /v1/responses/{id}
    DELETE /v1/responses/{id}
    POST   /v1/completions

Environment variables:
    HOST            address to listen on (default 127.0.0.1)
    PORT            port to listen on (default 8000)
    API_KEY         if set, clients must send "Authorization: Bearer <API_KEY>"
    DEFAULT_MODEL   model for /v1/responses requests that name none
"""

import contextlib
import hmac
import itertools
import json
import os
import re
import sys
import tempfile
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, field

from flask import Flask, Response, jsonify, request
from werkzeug.exceptions import HTTPException

from claude_cli import ClaudeError, run_claude, text_delta

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8000"))
API_KEY = os.environ.get("API_KEY", "")
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "claude-opus-5-6")

# The CLI cannot list models, so these are the ones advertised by /v1/models.
# Any other "claude-..." name is still passed through to the CLI.
MODELS = ["claude-fable-5-2", "claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"]

EFFORTS = {"none": "low", "minimal": "low", "low": "low", "medium": "medium",
           "high": "high", "xhigh": "xhigh", "max": "max"}
FINISH_REASONS = {"max_tokens": "length", "refusal": "content_filter"}

# Features that would change the shape or meaning of the answer are refused.
UNSUPPORTED = ["functions", "logprobs", "top_logprobs", "audio", "suffix", "echo",
               "background", "conversation", "web_search_options"]
# Tuning knobs the CLI doesn't have are accepted, ignored and logged.
IGNORED = ["temperature", "top_p", "frequency_penalty", "presence_penalty", "logit_bias",
           "seed", "max_tokens", "max_completion_tokens", "max_output_tokens"]

MAX_STORED_RESPONSES = 1000

# Client tools reach the CLI through an MCP server (tool_stub.py), which prefixes their names.
TOOL_STUB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tool_stub.py")
TOOL_PREFIX = "mcp__client__"
MAX_TOOL_DESCRIPTION = 2000  # the CLI cuts longer ones short
TOOL_ENV = {
    "ENABLE_TOOL_SEARCH": "false",  # show Claude every tool up front
    "MCP_CONNECTION_NONBLOCKING": "false",  # wait for the tools before starting
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
}

app = Flask(__name__)
app.json.sort_keys = False
# id -> (response object, conversation so far); lost when the server stops.
stored_responses: OrderedDict[str, tuple[dict, list]] = OrderedDict()


# ---------------------------------------------------------------- errors

class ApiError(Exception):
    def __init__(self, message, status=400, param=None, code=None):
        super().__init__(message)
        self.status = status
        kind = {401: "authentication_error", 429: "rate_limit_error"}.get(
            status, "invalid_request_error" if status < 500 else "server_error")
        self.body = {"message": message, "type": kind, "param": param, "code": code}


def from_claude_error(error: ClaudeError) -> ApiError:
    status = error.status
    if status == 404:
        return ApiError(str(error), 404, "model", "model_not_found")
    if status == 429:
        return ApiError(str(error), 429, code="rate_limit_exceeded")
    # 401/403 mean the server's own claude login is broken, not the client's key.
    return ApiError(str(error), status if status in (400, 413) else 502)


@app.errorhandler(ApiError)
def handle_api_error(error):
    return jsonify(error=error.body), error.status


@app.errorhandler(ClaudeError)
def handle_claude_error(error):
    return handle_api_error(from_claude_error(error))


@app.errorhandler(HTTPException)
def handle_http_error(error):
    message = error.description
    if error.code in (404, 405):
        message = f"{request.method} {request.path} is not supported by this server."
    return handle_api_error(ApiError(message, error.code))


@app.errorhandler(Exception)
def handle_crash(error):
    app.logger.exception("Unhandled error")
    return handle_api_error(ApiError("Internal server error.", 500))


@app.before_request
def check_key():
    if API_KEY:
        expected = f"Bearer {API_KEY}".encode()
        given = request.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(given, expected):
            raise ApiError("Incorrect API key provided.", 401, code="invalid_api_key")


# ---------------------------------------------------------------- request parsing

def read_body(allow_tools=False) -> dict:
    body = request.get_json()
    if not isinstance(body, dict):
        raise ApiError("The request body must be a JSON object.")
    for name in UNSUPPORTED + ([] if allow_tools else ["tools"]):
        if body.get(name):
            raise ApiError(f"'{name}' is not supported by this server.", param=name,
                           code="unsupported_parameter")
    for name in ("n", "best_of"):
        if body.get(name) not in (None, 1):
            raise ApiError(f"Only {name}=1 is supported.", param=name)
    if ignored := [name for name in IGNORED if body.get(name) is not None]:
        app.logger.warning("Ignoring parameters: %s", ", ".join(ignored))
    return body


def check_model(name) -> str:
    if isinstance(name, str) and re.fullmatch(r"claude-[\w.\-\[\]]+", name):
        return name
    if not name:
        raise ApiError("You must provide a model parameter.", param="model")
    raise ApiError(f"The model '{name}' does not exist. See /v1/models.", 404, "model",
                   "model_not_found")


def image_block(url) -> dict:
    if isinstance(url, str):
        if match := re.fullmatch(r"data:(image/[\w.+-]+);base64,(.+)", url, re.DOTALL):
            return {"type": "image", "source": {
                "type": "base64", "media_type": match[1], "data": match[2]}}
        if url.startswith(("https://", "http://")):
            return {"type": "image", "source": {"type": "url", "url": url}}
    raise ApiError("Images must be an http(s) URL or a base64 data URL.")


def parse_content(content) -> list[dict]:
    """Turn OpenAI message content (Chat or Responses style) into Claude blocks."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if not isinstance(content, list):
        raise ApiError("Message content must be a string or an array.")
    blocks = []
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in ("text", "input_text", "output_text") and isinstance(part.get("text"), str):
            if part["text"]:
                blocks.append({"type": "text", "text": part["text"]})
        elif kind == "refusal":
            blocks.append({"type": "text", "text": str(part.get("refusal"))})
        elif kind == "image_url" and isinstance(part.get("image_url"), dict):
            blocks.append(image_block(part["image_url"].get("url")))
        elif kind == "input_image":
            blocks.append(image_block(part.get("image_url")))
        else:
            raise ApiError(f"Unsupported or invalid content part: {kind!r}.")
    return blocks


def escape_tags(text: str) -> str:
    """Stop text from outside (a web page, a file) from faking the transcript's own tags."""
    return re.sub(r"<(?=/?(?:message|tool_call|tool_result)\b)", "&lt;", text)


def parse_tool_calls(calls) -> list[dict]:
    """Turn an assistant message's earlier tool calls into transcript text."""
    blocks = []
    for call in calls or []:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict):
            raise ApiError("Only function tool calls are supported.", param="messages")
        blocks.append({"type": "text", "text":
                       f'<tool_call id="{call.get("id")}" name="{function.get("name")}">'
                       f'{escape_tags(str(function.get("arguments") or "{}"))}</tool_call>'})
    return blocks


def parse_tool_result(item) -> list[dict]:
    blocks = [{**b, "text": escape_tags(b["text"])} if b["type"] == "text" else b
              for b in parse_content(item.get("content"))]
    return [{"type": "text", "text": f'<tool_result id="{item.get("tool_call_id")}">'},
            *blocks, {"type": "text", "text": "</tool_result>"}]


def parse_tools(body) -> tuple[list[dict], str]:
    """Return the client's tools in MCP form and an instruction for its tool_choice."""
    tools, given = [], body.get("tools") or []
    if not isinstance(given, list):
        raise ApiError("'tools' must be an array.", param="tools")
    for tool in given:
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(function, dict) or tool.get("type") != "function":
            raise ApiError("Only tools of type 'function' are supported.", param="tools")
        name, parameters = function.get("name"), function.get("parameters") or {}
        if not isinstance(name, str) or not re.fullmatch(r"[\w-]{1,64}", name, re.ASCII):
            raise ApiError(f"Invalid tool name: {name!r}.", param="tools")
        if not isinstance(parameters, dict):
            raise ApiError(f"The parameters of tool '{name}' must be an object.", param="tools")
        tools.append({"name": name, "description": function.get("description") or "",
                      "inputSchema": {"properties": {}, **parameters, "type": "object"}})

    choice = body.get("tool_choice") or "auto"
    if choice == "none":
        return [], ""
    if choice == "auto":
        return tools, ""
    # The CLI can't force a tool call, so these are requests to Claude, not guarantees.
    if choice == "required":
        return tools, "You must call at least one tool in this reply."
    function = choice.get("function") if isinstance(choice, dict) else None
    name = function.get("name") if isinstance(function, dict) else None
    if name not in [tool["name"] for tool in tools]:
        raise ApiError("Unsupported or invalid tool_choice.", param="tool_choice")
    return ([tool for tool in tools if tool["name"] == name],
            f"You must call the tool {TOOL_PREFIX}{name} in this reply.")


def parse_messages(items, param) -> list[tuple[str, list]]:
    """Return the conversation as (role, blocks) pairs."""
    if not isinstance(items, list) or not items:
        raise ApiError(f"'{param}' must be a non-empty array.", param=param)
    messages = []
    for item in items:
        if not isinstance(item, dict):
            raise ApiError(f"Each entry in '{param}' must be an object.", param=param)
        if item.get("type") == "reasoning":
            continue
        role = {"developer": "system"}.get(item.get("role"), item.get("role"))
        if role == "tool" and param == "messages":
            messages.append((role, parse_tool_result(item)))
            continue
        if item.get("type", "message") != "message" or role not in ("system", "user", "assistant"):
            raise ApiError(f"Unsupported entry in '{param}': "
                           f"type={item.get('type')!r}, role={item.get('role')!r}.", param=param)
        blocks = parse_content(item.get("content"))
        if role == "assistant":
            blocks += parse_tool_calls(item.get("tool_calls"))
        messages.append((role, blocks))
    return messages


def parse_format(fmt) -> tuple[str, dict | None]:
    """Return (kind, schema) for a response_format / text.format object."""
    if not fmt:
        return "text", None
    kind = fmt.get("type") if isinstance(fmt, dict) else None
    if kind in ("text", "json_object"):
        return kind, None
    if kind == "json_schema":
        schema = (fmt.get("json_schema") or fmt).get("schema")  # Chat nests it, Responses doesn't
        if isinstance(schema, dict):
            return kind, schema
    raise ApiError("Unsupported or invalid response format.", param="response_format")


# ---------------------------------------------------------------- running claude

@dataclass
class Generation:
    """One model run. Iterate over text(); the other fields are set when it ends."""
    model: str
    messages: list
    effort: str | None = None
    format: tuple = ("text", None)
    stop: list = field(default_factory=list)
    tools: list = field(default_factory=list)  # in MCP form, see parse_tools
    tool_instruction: str = ""
    parallel_tool_calls: bool = True
    tool_calls: list = field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0

    def __post_init__(self):
        if self.effort is not None and self.effort not in EFFORTS:
            raise ApiError(f"Invalid reasoning effort: {self.effort!r}.", param="reasoning_effort")
        if isinstance(self.stop, str):
            self.stop = [self.stop]
        self.stop = self.stop or []
        if not all(isinstance(s, str) and s for s in self.stop):
            raise ApiError("'stop' must be a string or an array of strings.", param="stop")
        if not any(blocks for role, blocks in self.messages if role != "system"):
            raise ApiError("The request contains no user input.")

    def prompt(self) -> tuple[str, list]:
        """Return the system prompt and the content of the single user turn.

        The CLI takes one user turn per run, so earlier turns are sent as a transcript.
        """
        system = [b["text"] for role, blocks in self.messages if role == "system"
                  for b in blocks if b["type"] == "text"]
        turns = [(role, blocks) for role, blocks in self.messages if role != "system" and blocks]
        if self.format[0] == "json_object":
            system.append("Reply with a single valid JSON object and nothing else: "
                          "no commentary and no code fences.")
        if self.tools:
            system.append(f"Your tools' names start with {TOOL_PREFIX}; these instructions and the "
                          "conversation may leave that prefix out. " + self.tool_instruction)
            system += [f"Full description of the tool {TOOL_PREFIX}{tool['name']}, which is cut "
                       f"short in the tool list:\n{tool['description']}" for tool in self.tools
                       if len(tool["description"]) > MAX_TOOL_DESCRIPTION]
        if len(turns) == 1 and turns[0][0] == "user":
            content = turns[0][1]
        else:
            system.append("The user turn holds the conversation so far, with each message in a "
                          "<message> tag. Write only the assistant's next message, without tags.")
            if any(role == "tool" for role, _ in turns) or self.tools:
                system.append("<tool_call> and <tool_result> tags record tool calls that already "
                              "ran and what they returned. Never write these tags yourself: to "
                              "use a tool, make a real tool call.")
            content = []
            for role, blocks in turns:
                content.append({"type": "text", "text": f'<message role="{role}">'})
                content += blocks
                content.append({"type": "text", "text": "</message>"})
        return "\n\n".join(system) or "You are a helpful assistant.", content

    def text(self) -> Iterator[str]:
        """Yield the answer in pieces, cut off at the first stop sequence."""
        if not self.stop:
            yield from self._raw_text()
            return
        pattern = re.compile("|".join(map(re.escape, self.stop)))
        keep = max(map(len, self.stop)) - 1  # a stop sequence may be split over pieces
        buffer, stopped = "", False
        for piece in self._raw_text():
            if stopped:
                continue  # read to the end so that the token counts arrive
            buffer += piece
            if match := pattern.search(buffer):
                buffer, stopped = buffer[:match.start()], True
                self.finish_reason = "stop"
            elif len(buffer) > keep:
                cut = len(buffer) - keep
                yield buffer[:cut]
                buffer = buffer[cut:]
        if stopped:
            self.finish_reason = "stop"
            self.tool_calls = []  # they came after the stop sequence
        if buffer:
            yield buffer

    def _raw_text(self) -> Iterator[str]:
        system, content = self.prompt()
        schema = self.format[1]
        # An empty working directory keeps this machine's files out of the context.
        with tempfile.TemporaryDirectory(prefix="claude-api-") as workdir:
            system_file = os.path.join(workdir, "system.txt")
            with open(system_file, "w", encoding="utf-8") as file:
                file.write(system)
            args = [
                f"--model={self.model}",
                f"--system-prompt-file={system_file}",
                "--input-format=stream-json",
                "--no-session-persistence",
                # Plain model only: no built-in tools, other MCP servers, hooks or skills.
                "--tools=", "--strict-mcp-config",
                # Safe mode would turn off the client's tools as well.
                "--restricted" if self.tools else "--safe-mode",
            ]
            if self.tools:
                args.append(f"--mcp-config={self._write_tools(workdir)}")
            if self.effort:
                args.append(f"--effort={EFFORTS[self.effort]}")
            if schema:
                args.append(f"--json-schema={json.dumps(schema)}")
            turn = {"type": "user", "message": {"role": "user", "content": content}}
            with contextlib.closing(run_claude(json.dumps(turn) + "\n", args, workdir,
                                               TOOL_ENV if self.tools else None)) as run:
                for message in run:
                    if self.tools and self._read_tool_calls(message):
                        return  # the client runs the tools, so stop the CLI here
                    if message["type"] == "result":
                        self._finish(message)
                        if schema:
                            if message.get("structured_output") is None:
                                raise ClaudeError("Claude returned no structured output.")
                            yield json.dumps(message["structured_output"], ensure_ascii=False)
                    elif not schema and (text := text_delta(message)):
                        yield text

    def _write_tools(self, workdir: str) -> str:
        """Write the files that give the CLI the client's tools; return the config's path."""
        tools_file = os.path.join(workdir, "tools.json")
        config_file = os.path.join(workdir, "mcp.json")
        with open(tools_file, "w", encoding="utf-8") as file:
            json.dump(self.tools, file)
        with open(config_file, "w", encoding="utf-8") as file:
            json.dump({"mcpServers": {"client": {
                "command": sys.executable, "args": [TOOL_STUB, tools_file]}}}, file)
        return config_file

    def _read_tool_calls(self, message: dict) -> bool:
        """Collect tool calls from a CLI message; True once Claude is waiting for results."""
        if message["type"] == "system" and message.get("subtype") == "init":
            loaded = message.get("tools", [])
            missing = [t["name"] for t in self.tools if TOOL_PREFIX + t["name"] not in loaded]
            if len(missing) == len(self.tools):
                raise ClaudeError("The claude CLI did not load the request's tools.")
            if missing:
                app.logger.warning("Tools not loaded by the CLI: %s", ", ".join(missing))
        elif message["type"] == "assistant":
            for block in message["message"]["content"]:
                if block["type"] == "tool_use" and block["name"].startswith(TOOL_PREFIX):
                    if self.tool_calls and not self.parallel_tool_calls:
                        continue
                    self.tool_calls.append({"id": block["id"], "type": "function", "function": {
                        "name": block["name"].removeprefix(TOOL_PREFIX),
                        "arguments": json.dumps(block["input"], ensure_ascii=False)}})
        elif message["type"] == "stream_event" and self.tool_calls:
            event = message["event"]
            if event["type"] == "message_delta" and event["delta"].get("stop_reason") == "tool_use":
                self._finish({"usage": event.get("usage", {})})
                self.finish_reason = "tool_calls"
                return True
        return False

    def _finish(self, result: dict):
        usage = result.get("usage", {})
        self.cached_tokens = usage.get("cache_read_input_tokens", 0)
        self.prompt_tokens = (usage.get("input_tokens", 0) + self.cached_tokens
                              + usage.get("cache_creation_input_tokens", 0))
        self.output_tokens = usage.get("output_tokens", 0)
        self.reasoning_tokens = (usage.get("output_tokens_details") or {}).get("thinking_tokens", 0)
        self.finish_reason = FINISH_REASONS.get(result.get("stop_reason"), "stop")


def sse(pieces: Iterator[str]) -> Response:
    return Response(pieces, mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def start(generation: Generation) -> Iterator[str]:
    """Wait for the first piece, so early failures get a proper HTTP status."""
    pieces = generation.text()
    first = next(pieces, None)
    return itertools.chain([] if first is None else [first], pieces)


def new_id(prefix: str) -> str:
    return prefix + uuid.uuid4().hex


# ---------------------------------------------------------------- models

def model_object(name):
    return {"id": name, "object": "model", "created": 0, "owned_by": "anthropic"}


@app.get("/v1/models")
def list_models():
    return jsonify(object="list", data=[model_object(name) for name in MODELS])


@app.get("/v1/models/<model>")
def get_model(model):
    if model not in MODELS:
        raise ApiError(f"The model '{model}' does not exist.", 404, "model", "model_not_found")
    return jsonify(model_object(model))


# ---------------------------------------------------------------- chat + legacy completions

def completion_usage(gen: Generation) -> dict:
    return {
        "prompt_tokens": gen.prompt_tokens,
        "completion_tokens": gen.output_tokens,
        "total_tokens": gen.prompt_tokens + gen.output_tokens,
        "prompt_tokens_details": {"cached_tokens": gen.cached_tokens, "audio_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": gen.reasoning_tokens, "audio_tokens": 0},
    }


@app.post("/v1/chat/completions")
def chat_completions():
    body = read_body(allow_tools=True)
    tools, tool_instruction = parse_tools(body)
    gen = Generation(
        model=check_model(body.get("model")),
        messages=parse_messages(body.get("messages"), "messages"),
        effort=body.get("reasoning_effort"),
        format=parse_format(body.get("response_format")),
        stop=body.get("stop"),
        tools=tools,
        tool_instruction=tool_instruction,
        parallel_tool_calls=body.get("parallel_tool_calls") is not False,
    )
    base = {"id": new_id("chatcmpl-"), "created": int(time.time()), "model": gen.model}

    def choice(finish_reason=None, **content):
        return {"index": 0, **content, "logprobs": None, "finish_reason": finish_reason}

    if body.get("stream"):
        def chunk(delta, finish_reason=None):
            return {**base, "object": "chat.completion.chunk",
                    "choices": [choice(finish_reason, delta=delta)]}
        return stream_completion(
            gen, body, chunk({"role": "assistant", "content": ""}),
            lambda text: chunk({"content": text}), lambda: chunk({}, gen.finish_reason),
            lambda: [chunk({"tool_calls": [{"index": index, **call}]})
                     for index, call in enumerate(gen.tool_calls)])

    text = "".join(gen.text())
    message = {"role": "assistant", "content": text, "refusal": None, "annotations": []}
    if gen.tool_calls:
        message.update(content=text or None, tool_calls=gen.tool_calls)
    return jsonify({**base, "object": "chat.completion",
                    "choices": [choice(gen.finish_reason, message=message)],
                    "usage": completion_usage(gen)})


@app.post("/v1/completions")
def completions():
    body = read_body()
    prompt = body.get("prompt")
    if isinstance(prompt, list) and len(prompt) == 1:
        prompt = prompt[0]
    if not isinstance(prompt, str) or not prompt:
        raise ApiError("'prompt' must be a single non-empty string.", param="prompt")
    gen = Generation(
        model=check_model(body.get("model")),
        messages=[("system", parse_content(
            "You are a text completion engine. Output only the text that follows on from the "
            "user's text, without repeating it or commenting on it. If it is a question or an "
            "instruction, output the answer.")), ("user", parse_content(prompt))],
        stop=body.get("stop"),
    )
    base = {"id": new_id("cmpl-"), "object": "text_completion", "created": int(time.time()),
            "model": gen.model}

    def completion(text, finish_reason=None):
        return {**base, "choices": [{"index": 0, "text": text, "logprobs": None,
                                     "finish_reason": finish_reason}]}

    if body.get("stream"):
        return stream_completion(gen, body, None, completion,
                                 lambda: completion("", gen.finish_reason))
    text = "".join(gen.text())
    return jsonify({**completion(text, gen.finish_reason), "usage": completion_usage(gen)})


def stream_completion(gen, body, opening, make_chunk, make_last, make_tools=list) -> Response:
    pieces = start(gen)

    def events():
        try:
            if opening:
                yield f"data: {json.dumps(opening)}\n\n"
            for text in pieces:
                yield f"data: {json.dumps(make_chunk(text))}\n\n"
        except ClaudeError as error:
            yield f"data: {json.dumps({'error': from_claude_error(error).body})}\n\n"
            return
        for chunk in make_tools():
            yield f"data: {json.dumps(chunk)}\n\n"
        last = make_last()
        yield f"data: {json.dumps(last)}\n\n"
        if (body.get("stream_options") or {}).get("include_usage"):
            yield f"data: {json.dumps({**last, 'choices': [], 'usage': completion_usage(gen)})}\n\n"
        yield "data: [DONE]\n\n"

    return sse(events())


# ---------------------------------------------------------------- responses

@app.post("/v1/responses")
def create_response():
    body = read_body()
    if body.get("prompt"):
        raise ApiError("Prompt templates are not supported by this server.", param="prompt",
                       code="unsupported_parameter")
    history = []
    previous = body.get("previous_response_id")
    if previous:
        history = find_response(previous)[1]
    given = body.get("input")
    if isinstance(given, str):
        given = [{"role": "user", "content": given}]
    messages = history + parse_messages(given, "input")
    instructions = body.get("instructions")
    reasoning = body.get("reasoning") or {}
    text_options = body.get("text") or {}
    gen = Generation(
        model=check_model(body.get("model") or DEFAULT_MODEL),
        # Instructions apply to this request only, so they stay out of the history.
        messages=[("system", parse_content(instructions))] + messages,
        effort=reasoning.get("effort"),
        format=parse_format(text_options.get("format")),
    )
    store = body.get("store") is not False
    message_id = new_id("msg_")
    base = {
        "id": new_id("resp_"), "object": "response", "created_at": int(time.time()),
        "status": "in_progress", "background": False, "error": None, "incomplete_details": None,
        "instructions": instructions, "max_output_tokens": body.get("max_output_tokens"),
        "model": gen.model, "output": [], "parallel_tool_calls": True,
        "previous_response_id": previous,
        "reasoning": {"effort": gen.effort, "summary": None}, "store": store,
        "temperature": body.get("temperature"), "text": {"format": {"type": "text"}, **text_options},
        "tool_choice": "auto", "tools": [], "top_p": body.get("top_p"), "truncation": "disabled",
        "usage": None, "user": body.get("user"), "metadata": body.get("metadata") or {},
    }

    def part(text):
        return {"type": "output_text", "text": text, "annotations": [], "logprobs": []}

    def item(status, content):
        return {"id": message_id, "type": "message", "status": status, "role": "assistant",
                "content": content}

    def finish(text):
        reason = {"length": "max_output_tokens",
                  "content_filter": "content_filter"}.get(gen.finish_reason)
        status = "incomplete" if reason else "completed"
        response = {
            **base, "status": status, "output": [item(status, [part(text)])],
            "incomplete_details": {"reason": reason} if reason else None,
            "usage": {
                "input_tokens": gen.prompt_tokens,
                "input_tokens_details": {"cached_tokens": gen.cached_tokens,
                                         "cache_write_tokens": 0},
                "output_tokens": gen.output_tokens,
                "output_tokens_details": {"reasoning_tokens": gen.reasoning_tokens},
                "total_tokens": gen.prompt_tokens + gen.output_tokens,
            },
        }
        if store:
            stored_responses[base["id"]] = (
                response, messages + [("assistant", parse_content(text))])
            while len(stored_responses) > MAX_STORED_RESPONSES:
                stored_responses.popitem(last=False)
        return response

    if not body.get("stream"):
        return jsonify(finish("".join(gen.text())))

    pieces = start(gen)
    sequence = itertools.count()

    def event(kind, **data):
        data = {"type": kind, "sequence_number": next(sequence), **data}
        return f"event: {kind}\ndata: {json.dumps(data)}\n\n"

    def events():
        at_item = {"output_index": 0}
        at_part = {"item_id": message_id, "output_index": 0, "content_index": 0}
        yield event("response.created", response=base)
        yield event("response.in_progress", response=base)
        yield event("response.output_item.added", **at_item, item=item("in_progress", []))
        yield event("response.content_part.added", **at_part, part=part(""))
        text = ""
        try:
            for piece in pieces:
                text += piece
                yield event("response.output_text.delta", **at_part, delta=piece, logprobs=[])
        except ClaudeError as error:
            code = "rate_limit_exceeded" if error.status == 429 else "server_error"
            yield event("response.failed", response={
                **base, "status": "failed", "error": {"code": code, "message": str(error)}})
            return
        response = finish(text)
        yield event("response.output_text.done", **at_part, text=text, logprobs=[])
        yield event("response.content_part.done", **at_part, part=part(text))
        yield event("response.output_item.done", **at_item, item=response["output"][0])
        yield event(f"response.{response['status']}", response=response)

    return sse(events())


def find_response(response_id) -> tuple[dict, list]:
    try:
        return stored_responses[response_id]
    except (KeyError, TypeError):
        raise ApiError(f"Response with id '{response_id}' not found.", 404) from None


@app.get("/v1/responses/<response_id>")
def get_response(response_id):
    return jsonify(find_response(response_id)[0])


@app.delete("/v1/responses/<response_id>")
def delete_response(response_id):
    find_response(response_id)
    stored_responses.pop(response_id, None)
    return jsonify(id=response_id, object="response", deleted=True)


if __name__ == "__main__":
    if HOST not in ("127.0.0.1", "localhost", "::1") and not API_KEY:
        sys.exit("Set API_KEY before listening on a non-local address.")
    app.run(host=HOST, port=PORT, threaded=True)
