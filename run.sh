docker build -t claude-container .
docker rm -f claude-container 2>/dev/null
docker run -d --name claude-container --env-file .env -p 127.0.0.1:8000:8000 claude-container
