# Docker — Local Development (Section 8.1)

## Prerequisites
- Docker Desktop installed and running on Windows 11
- `.env` file present in project root with `GROQ_API_KEY=...`
- Project has been run at least once natively (so HuggingFace model cache
  exists at `%USERPROFILE%\.cache\huggingface`)

---

## Build the image

Run from the project root (the folder containing `Dockerfile`):

```powershell
docker build -t rag-system:latest .
```

**Expected build time:** 3–8 minutes on first build (pip install is the slow
part). Subsequent builds that only change app code take ~10 seconds because
the pip layer is cached.

**Expected image size:** ~1.8 GB
(python:3.11-slim 150MB + pip packages ~1.5GB + app code ~5MB)

---

## Run the container

```powershell
docker run -d `
  --name docchat `
  -p 8501:8501 `
  --env-file .env `
  -v "${PWD}\data:/app/data" `
  -v "${env:USERPROFILE}\.cache\huggingface:/root/.cache/huggingface" `
  rag-system:latest
```

Then open: http://localhost:8501

### What each flag does

| Flag | Purpose |
|------|---------|
| `-d` | Run in background (detached) |
| `--name docchat` | Give the container a memorable name |
| `-p 8501:8501` | Map host port 8501 → container port 8501 |
| `--env-file .env` | Pass GROQ_API_KEY (never baked into the image) |
| `-v "${PWD}\data:/app/data"` | Persist ChromaDB + SQLite + logs across restarts |
| `-v "...huggingface:/root/.cache/huggingface"` | Reuse existing model cache — no re-download |

---

## Useful commands

```powershell
# View live logs
docker logs -f docchat

# Stop the container
docker stop docchat

# Start it again (data is preserved via volumes)
docker start docchat

# Remove the container (data still preserved in ./data/)
docker rm docchat

# Rebuild after code changes (pip layer stays cached)
docker build -t rag-system:latest .
docker stop docchat
docker rm docchat
# then run again with the same docker run command above

# Check container health
docker inspect --format='{{.State.Health.Status}}' docchat

# Open a shell inside the running container (for debugging)
docker exec -it docchat bash
```

---

## Troubleshooting

**"Port 8501 already in use"**
Your native Streamlit is still running. Either stop it first or change
the host port: replace `-p 8501:8501` with `-p 8502:8501` and open
http://localhost:8502 instead.

**Container starts then immediately exits**
```powershell
docker logs docchat
```
Most common cause: `.env` file missing or `GROQ_API_KEY` not set.

**"Model not found" or slow first query inside Docker**
The HuggingFace volume mount path may be wrong. Verify:
```powershell
docker exec -it docchat ls /root/.cache/huggingface/hub
```
You should see `models--cross-encoder--ms-marco-MiniLM-L-6-v2` and
`models--sentence-transformers--all-MiniLM-L6-v2`. If the folder is
empty, the mount didn't work — check the path in the `-v` flag.

**Documents uploaded natively don't appear in Docker (or vice versa)**
ChromaDB and SQLite files are in `./data/` which IS shared via the
`-v "${PWD}\data:/app/data"` mount. Both the native app and the container
use the same data folder — they will share documents. Stop one before
starting the other to avoid two processes writing to the same ChromaDB
files simultaneously.
