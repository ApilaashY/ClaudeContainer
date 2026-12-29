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
UNSUPPORTED = ["tools", "functions", "logprobs", "top_logprobs", "audio", "suffix", "echo",
               "background", "conversation", "web_search_options"]
# Tuning knobs the CLI doesn't have are accepted, ignored and logged.
IGNORED = ["temperature", "top_p", "frequency_penalty", "presence_penalty", "logit_bias",
           "seed", "max_tokens", "max_completion_tokens", "max_output_tokens"]

MAX_STORED_RESPONSES = 1000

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

def read_body() -> dict:
    body = request.get_json()
    if not isinstance(body, dict):
        raise ApiError("The request body must be a JSON object.")
    for name in UNSUPPORTED:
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
        if item.get("type", "message") != "message" or role not in ("system", "user", "assistant"):
            raise ApiError(f"Unsupported entry in '{param}': "
                           f"type={item.get('type')!r}, role={item.get('role')!r}.", param=param)
        messages.append((role, parse_content(item.get("content"))))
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
        if len(turns) == 1 and turns[0][0] == "user":
            content = turns[0][1]
        else:
            system.append("The user turn holds the conversation so far, with each message in a "
                          "<message> tag. Write only the assistant's next message, without tags.")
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
                # Plain model only: no tools, MCP servers, hooks, skills or CLAUDE.md.
                "--tools=", "--strict-mcp-config", "--safe-mode",
            ]
            if self.effort:
                args.append(f"--effort={EFFORTS[self.effort]}")
            if schema:
                args.append(f"--json-schema={json.dumps(schema)}")
            turn = {"type": "user", "message": {"role": "user", "content": content}}
            with contextlib.closing(run_claude(json.dumps(turn) + "\n", args, workdir)) as run:
                for message in run:
                    if message["type"] == "result":
                        self._finish(message)
                        if schema:
                            if message.get("structured_output") is None:
                                raise ClaudeError("Claude returned no structured output.")
                            yield json.dumps(message["structured_output"], ensure_ascii=False)
                    elif not schema and (text := text_delta(message)):
                        yield text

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
    body = read_body()
    gen = Generation(
        model=check_model(body.get("model")),
        messages=parse_messages(body.get("messages"), "messages"),
        effort=body.get("reasoning_effort"),
        format=parse_format(body.get("response_format")),
        stop=body.get("stop"),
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
            lambda text: chunk({"content": text}), lambda: chunk({}, gen.finish_reason))

    message = {"role": "assistant", "content": "".join(gen.text()), "refusal": None,
               "annotations": []}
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


def stream_completion(gen, body, opening, make_chunk, make_last) -> Response:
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
