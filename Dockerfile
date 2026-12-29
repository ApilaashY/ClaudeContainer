# Claude Code CLI, signed in with your own account, plus the Python apps here.
# The same commands work on macOS, Windows and Linux.
#
# 1. Once, on your computer: run `claude setup-token` and approve it in the browser.
# 2. Put these two lines in a file named .env next to this Dockerfile:
#        CLAUDE_CODE_OAUTH_TOKEN=<the token it printed>
#        API_KEY=<any password you make up; only server.py uses it>
# 3. docker build -t claude-container .
# 4. Run the API in server.py, at http://localhost:8000:
#        docker run --rm --env-file .env -p 127.0.0.1:8000:8000 claude-container
#    or ask a single question with main.py:
#        docker run --rm --env-file .env claude-container python main.py "your question"
#
# Secrets are passed at run time and never stored in the image. Keep .env private.

FROM python:3.13-slim

# curl is needed by the Claude installer, git by some Claude Code features.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash app

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

USER app
ENV PATH="/home/app/.local/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    DISABLE_AUTOUPDATER=1

# The installer picks the right build for the CPU (Intel/AMD or ARM).
# Download first, so that a failed download fails the build.
RUN curl -fsSL https://claude.ai/install.sh -o /tmp/install.sh \
    && bash /tmp/install.sh \
    && rm /tmp/install.sh \
    && claude --version

# The Python apps. Only .py files, so .env is never copied.
COPY *.py ./

# server.py must listen on all interfaces for Docker to reach it.
ENV HOST=0.0.0.0 \
    PORT=8000
EXPOSE 8000

# Lets `docker stop` and Ctrl+C shut Python down straight away.
STOPSIGNAL SIGINT

CMD ["python", "server.py"]
