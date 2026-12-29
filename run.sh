docker build -t claude-container .
docker run --rm --env-file .env -p 127.0.0.1:8000:8000 claude-container python server.py