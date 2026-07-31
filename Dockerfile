# ── Dockerfile for RAG System (Section 8.1) ───────────────────────────────────
#
# Target:      Local Docker Desktop on Windows 11
# Base:        python:3.11-slim  (matches project Python 3.11.9; slim saves
#              ~400MB vs full image; NOT alpine — PyMuPDF + sentence-transformers
#              require glibc which alpine's musl libc does not provide)
#
# Layer order: OS deps → pip install → app code
# Rationale:   Docker caches layers; ordering least-to-most-volatile means a
#              code-only change skips the slow pip install layer entirely.
#
# HuggingFace model cache (Option B):
#   Models are NOT downloaded during build.  At runtime the host's existing
#   ~/.cache/huggingface is bind-mounted to /root/.cache/huggingface inside
#   the container (see README / run command below).  This reuses the ~590MB
#   of models already downloaded during development — zero extra download,
#   zero image bloat.
#
# Runtime volumes needed (see run command):
#   ./data/vectorstore  →  ChromaDB files
#   ./data/sqlite       →  SQLite DB (conversation history + document registry)
#   ./data/logs         →  loguru log files
#   ./data/uploads      →  uploaded document files
#
# Groq API key:
#   Passed via --env-file .env at runtime — never baked into the image.
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: base OS setup ────────────────────────────────────────────────────
FROM python:3.11-slim

# Metadata
LABEL maintainer="rag-system"
LABEL description="DocChat RAG system — Streamlit + ChromaDB + Groq"

# Prevent Python from writing .pyc files to disk (cleaner container FS)
# and force stdout/stderr to be unbuffered (logs appear immediately).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# ── Stage 2: OS-level dependencies ───────────────────────────────────────────
# These are needed by:
#   - PyMuPDF (libmupdf): build-essential, libfreetype6
#   - python-docx: no native deps beyond libc
#   - sentence-transformers: no native deps beyond libc
#   - General: curl (healthcheck), ca-certificates (HTTPS to Groq/HuggingFace)
#
# We clean up apt cache in the same RUN layer to keep the layer small —
# splitting into two RUN commands would preserve the cache in a separate layer.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libfreetype6 \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ── Stage 3: Python dependencies ─────────────────────────────────────────────
# Copy ONLY requirements.txt first (not the whole project).
# Docker will cache this layer and skip pip install on future builds
# as long as requirements.txt hasn't changed — even if app code changed.
WORKDIR /app
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ── Stage 4: Application code ─────────────────────────────────────────────────
# Copied last so code changes don't invalidate the pip layer above.
# .dockerignore excludes: venv/, data/, __pycache__/, .git/, *.pyc, .env
COPY backend/   ./backend/
COPY frontend/  ./frontend/

# ── Stage 5: Data directories ─────────────────────────────────────────────────
# Create the directory structure that settings.py expects.
# At runtime these are bind-mounted from the host so data persists across
# container restarts — these RUN commands just ensure the paths exist if
# somehow the mounts aren't provided (e.g. quick test run without -v flags).
RUN mkdir -p \
        data/uploads \
        data/vectorstore \
        data/sqlite \
        data/logs

# ── Streamlit configuration ───────────────────────────────────────────────────
# Write a minimal config.toml so Streamlit doesn't prompt for email on
# first run and doesn't check for updates (both would block startup).
# headless=true is required for non-interactive container environments.
RUN mkdir -p /root/.streamlit && cat > /root/.streamlit/config.toml << 'TOML'

[server]
headless = true
enableCORS = false
enableXsrfProtection = false
port = 8501

[browser]
gatherUsageStats = false
TOML

# ── Expose port ───────────────────────────────────────────────────────────────
EXPOSE 8501

# ── Healthcheck ───────────────────────────────────────────────────────────────
# Docker will mark the container unhealthy if Streamlit stops responding.
# 30s start period gives the cross-encoder model time to load on first start.
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# ── Entrypoint ────────────────────────────────────────────────────────────────
# --server.address=0.0.0.0  required so the port is reachable from outside
#                            the container (default 127.0.0.1 is not).
CMD ["streamlit", "run", "frontend/app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501"]
