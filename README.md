# ClaudeContainer

Run Claude Code in a Docker container, signed in with your own Claude subscription, and use it through a local OpenAI-compatible API protected by a key you choose.

This lets your own scripts and tools talk to Claude even if your plan doesn't include API access.

```
your script ──(API_KEY)──▶ server.py ──▶ claude CLI ──(subscription token)──▶ Claude
                           └────── Docker container ──────┘
```

The key is **not** an Anthropic API key. It is a password you make up, and it only works with your own server. Requests count towards your subscription's usage limits.

## Requirements

- Docker
- A Pro, Max, Ultra, Team or Enterprise Claude plan
- [Claude Code](https://code.claude.com/docs) on your computer, to create the token

## Setup

1. Create a token and approve it in the browser. It lasts one year.

   ```bash
   claude setup-token
   ```

2. Create a file named `.env` next to the `Dockerfile`:

   ```env
   CLAUDE_CODE_OAUTH_TOKEN=<the token it printed>
   API_KEY=<a long random password you make up>
   ```

   `openssl rand -hex 32` generates a good `API_KEY`. Don't put quotes around the values.

3. Build the image and start the server:

   ```bash
   ./run.sh
   ```

   Or run the two steps yourself:

   ```bash
   docker build -t claude-container .
   docker run --rm --env-file .env -p 127.0.0.1:8000:8000 claude-container
   ```

The API is now at `http://localhost:8000/v1`. `run.sh` runs it in the background: see its logs with `docker logs -f claude-container` and stop it with `docker stop claude-container`. If you ran the steps yourself, press Ctrl+C to stop it.

## Usage

Replace `your-api-key` with the `API_KEY` from your `.env`.

### curl

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-opus-5-6",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="your-api-key")

stream = client.chat.completions.create(
    model="claude-opus-5-6",
    messages=[{"role": "user", "content": "Write a haiku about containers."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Other OpenAI-compatible tools should work if they let you set the base URL and stick to the features below.

## API

| Method | Path | Notes |
| --- | --- | --- |
| `GET` | `/v1/models`, `/v1/models/{model}` | Fixed list of models |
| `POST` | `/v1/chat/completions` | Streaming supported |
| `POST` | `/v1/responses` | Streaming and `previous_response_id` supported |
| `GET`, `DELETE` | `/v1/responses/{id}` | Read or delete a stored response |
| `POST` | `/v1/completions` | Legacy text completions, streaming supported |

`/v1/models` lists `claude-fable-5-2`, `claude-opus-5-6`, `claude-sonnet-5-6` and `claude-haiku-5-5`. Any other `claude-...` name is passed on to the CLI. What you can use depends on your plan.

**Supported:** system prompts, multi-turn conversations, tool (function) calling on `/v1/chat/completions`, image input (URL or base64), reasoning effort, JSON mode and JSON schemas. Stop sequences work on the two completions endpoints.

**Accepted but ignored** (logged as a warning): `temperature`, `top_p`, `frequency_penalty`, `presence_penalty`, `logit_bias`, `seed`, `max_tokens`, `max_completion_tokens`, `max_output_tokens`.

**Rejected with an error:** tools on the other endpoints, the legacy `functions` parameter, log probabilities, audio, `n` above 1, background responses, web search options and prompt templates.

### Good to know

- Each request starts a new `claude` process, so expect some extra delay. A run is stopped after 10 minutes.
- Claude Code's own tools, MCP servers, hooks and skills are turned off, so requests can't run commands or edit files.
- Tools you send with a request are described to Claude, but never run here: the calls are returned for your program to run. `tool_choice` values that force a call are passed on as an instruction, so Claude may occasionally not follow them. When streaming, each tool call arrives whole in one chunk.
- Earlier messages in a conversation are sent to Claude as a transcript in a single turn.
- Stored responses are kept in memory (up to 1,000) and are lost when the server stops.

## Configuration

Set these in `.env`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `CLAUDE_CODE_OAUTH_TOKEN` | none | Your subscription token (required) |
| `API_KEY` | none | Key that clients must send (required in the container) |
| `DEFAULT_MODEL` | `claude-opus-5-6` | Model for `/v1/responses` requests that don't name one |
| `HOST` | `0.0.0.0` in the container, otherwise `127.0.0.1` | Address to listen on |
| `PORT` | `8000` | Port to listen on; if you change it, change the `-p` option too |

## Security

- Keep `.env` private: the token in it gives access to your Claude subscription. Git ignores the file, and it is never copied into the image.
- The commands above publish the port on `127.0.0.1` only, so other machines can't reach it. Keep it that way: the server uses plain HTTP and Flask's development server.

## Running without Docker

With Python 3.10 or later and the `claude` CLI installed and signed in:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
API_KEY=your-api-key python server.py
```

If `API_KEY` isn't set, the server accepts requests without a key, but only listens on local addresses.

## Files

| File | Purpose |
| --- | --- |
| `server.py` | The OpenAI-compatible API; the image's default command |
| `claude_cli.py` | Runs the `claude` CLI and reads its output |
| `tool_stub.py` | Shows a request's tools to the CLI, without running them |
| `main.py` | Asks one question from the command line, without the API |
| `Dockerfile` | Python, the Claude Code CLI and the apps |
| `run.sh` | Builds the image and starts the server |
| `openai_api_endpoints.json` | Reference copy of the OpenAI API spec; not used at run time |

To check that your token works, ask a single question:

```bash
docker run --rm --env-file .env claude-container python main.py "Hello!"
```
