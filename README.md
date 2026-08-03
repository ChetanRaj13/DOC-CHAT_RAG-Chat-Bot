# 💬 DocChat — RAG-Powered Document Assistant

A production-ready **Retrieval-Augmented Generation (RAG)** system that lets you upload documents and chat with them using AI. Built with a custom hybrid retrieval pipeline, a premium React UI, a resume parser and candidate matching engine, and a Telegram bot integration.

> Built as an internship project at **Cello World Limited** · TISS B.S. Analytics & Sustainability Studies

---

## ✨ Features

### Document Chat
- Upload PDF or DOCX files and ask natural language questions about them
- Every answer includes numbered, clickable **source citations** pointing to the exact page
- Multi-turn **conversation memory** — follow-up questions understand prior context
- Honest **thin-context detection** — flags answers when source coverage is limited
- Hard short-circuit when nothing relevant is found — no hallucinated answers

### Hybrid Retrieval Pipeline
- **Dense vector search** (semantic similarity via `all-MiniLM-L6-v2` on ONNX Runtime)
- **BM25 keyword search** (exact-term matching)
- **Reciprocal Rank Fusion** — merges both result sets by rank position, not raw score
- **Optional cross-encoder re-ranking** — narrows top 20 candidates to top 5 with high precision; on by default locally, off on RAM-constrained deploys (`ENABLE_RERANKER=false`)

### Resume Parser & Candidate Matcher
- Upload resumes (PDF/DOCX) — extracts name, email, phone, location, LinkedIn, education, experience, skills via LLM
- Paste a job description and get a **ranked list of candidates** with a 0–100% match score and one-line explanation per candidate
- Full candidate profile panel with structured extracted fields

### Session Management
- Recent Chats with **search, inline rename, and delete**
- **Star** important conversations to pin them
- **Public share links** — anyone with the link can view a read-only transcript

### Telegram Bot
- Ask questions about pre-loaded documents directly in Telegram
- Per-user conversation memory via `session_id = telegram-{chat_id}`
- Rate limiting, `/start` and `/help` commands, markdown formatting, automatic message splitting for long answers

---

## Architecture

```
User (React UI / Telegram)
        ↓
FastAPI (main.py) — single server, port 8000
        ↓
┌──────────────────────────────────────────────┐
│              RAG Pipeline                    │
│  Parse → Chunk → Embed → Store              │
│  Query → Dense + BM25 → RRF → [Re-rank]     │   [Re-rank] optional
│  Prompt → Groq LLM → Cited Answer           │
└──────────────────────────────────────────────┘
        ↓
ChromaDB (vectors) + SQLite (metadata, history, sessions, resumes)
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | FastAPI + Uvicorn |
| Embeddings | `all-MiniLM-L6-v2` via fastembed / ONNX Runtime (local CPU, free) |
| Vector DB | ChromaDB 0.5.15 (file-based) |
| Keyword Search | BM25 (`rank_bm25`) |
| Re-ranking | Cross-encoder `ms-marco-MiniLM-L-6-v2` (optional — `ENABLE_RERANKER=true`) |
| LLM | Groq API — `openai/gpt-oss-120b` |
| Metadata / History | SQLite via SQLAlchemy |
| Document Parsing | PyMuPDF (PDF), python-docx (DOCX) |
| Frontend | React 18 + Babel Standalone (CDN, no build step) |
| Telegram | httpx webhook handler |

Everything is free/open-source except the Groq API, which has a generous free tier.

---

## Project Structure

```
rag-system/
├── main.py                          # FastAPI entry point
├── requirements.txt
├── pytest.ini / pyproject.toml      # Test configuration
├── Dockerfile / .dockerignore       # Docker support
├── .env.example                     # Environment variable template
│
├── backend/
│   ├── core/
│   │   ├── config.py                # Pydantic settings (reads .env)
│   │   └── logging.py               # Loguru logger singleton
│   ├── ingestion/
│   │   ├── pipeline.py              # Parse → clean → chunk orchestrator
│   │   ├── chunker.py / cleaner.py
│   │   └── parsers/                 # PDF + DOCX parsers
│   ├── embeddings/
│   │   └── sentence_transformer.py  # Embedding singleton (fastembed/ONNX backend, name kept)
│   ├── vectorstore/
│   │   ├── chroma.py                # ChromaDB singleton
│   │   └── ingest.py                # End-to-end ingestion entry point
│   ├── retrieval/
│   │   ├── retriever.py             # Hybrid retrieval orchestrator
│   │   ├── fusion.py                # Reciprocal Rank Fusion
│   │   ├── bm25_index.py
│   │   ├── reranker.py              # Optional cross-encoder re-ranking (lazy-loaded)
│   │   └── citations.py             # Citation extraction
│   ├── llm/
│   │   ├── pipeline.py              # RAGPipeline — main orchestrator
│   │   ├── groq_llm.py              # Groq API client with retry/backoff
│   │   ├── prompt_builder.py
│   │   └── response.py              # RAGResponse dataclass
│   ├── memory/
│   │   ├── models.py                # SQLAlchemy ORM models (4 tables)
│   │   ├── db.py                    # Engine + session factory
│   │   ├── history.py               # ConversationHistory
│   │   ├── documents.py             # DocumentRegistry
│   │   ├── sessions.py              # ChatSessionRegistry
│   │   └── resumes.py               # ResumeRegistry
│   ├── resume/
│   │   ├── extractor.py             # LLM-based field extraction
│   │   └── matcher.py               # JD → ranked candidate matching
│   ├── api/routes/
│   │   ├── documents.py             # GET/POST/DELETE /api/documents
│   │   ├── chat.py                  # POST /api/chat
│   │   ├── sessions.py              # /api/sessions/* + /api/share/*
│   │   ├── resumes.py               # /api/resumes/* + /api/resumes/match
│   │   └── telegram.py              # POST /telegram/webhook
│   └── startup_ingest.py            # Auto-ingest docs on cold start
│
├── frontend/
│   └── index.html                   # Complete React app (single file, CDN)
│
├── data/
│   ├── bot_documents/               # Fixed source docs for Telegram bot
│   ├── uploads/
│   ├── vectorstore/
│   └── sqlite/
│
└── tests/
    ├── conftest.py
    ├── test_ingestion.py
    ├── test_vectorstore.py
    ├── test_retrieval.py
    ├── test_llm.py
    ├── test_memory.py
    ├── test_multidoc.py
    ├── test_workspaces.py
    └── test_performance.py
```

---

## Quick Start

### Prerequisites
- Python 3.11
- A free [Groq API key](https://console.groq.com)

### 1. Clone and set up

```bash
git clone https://github.com/ChetanRaj13/DOC-CHAT_RAG-Chat-Bot.git
cd DOC-CHAT_RAG-Chat-Bot

# Windows
py -3.11 -m venv venv
venv\Scripts\activate

# macOS/Linux
python3.11 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Open `.env` and add your keys:

```env
GROQ_API_KEY=your_groq_api_key_here
TELEGRAM_BOT_TOKEN=your_telegram_bot_token_here   # only needed for Telegram bot
```

### 3. Run

```bash
uvicorn main:app --reload --port 8000
```

Open `http://127.0.0.1:8000` — the React UI loads automatically.
Interactive API docs at `http://127.0.0.1:8000/docs`.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/documents` | List uploaded documents |
| `POST` | `/api/documents/upload` | Upload a PDF or DOCX |
| `DELETE` | `/api/documents/{id}` | Delete a document |
| `POST` | `/api/chat` | Send a question, get a cited answer |
| `GET` | `/api/sessions` | List recent chats (`?starred=true` for starred only) |
| `GET` | `/api/sessions/{id}` | Full transcript for a session |
| `PATCH` | `/api/sessions/{id}` | Rename a chat |
| `PATCH` | `/api/sessions/{id}/star` | Star or unstar a chat |
| `POST` | `/api/sessions/{id}/share` | Create a public share link |
| `DELETE` | `/api/sessions/{id}` | Delete a chat and all its history |
| `GET` | `/api/share/{token}` | Public read-only chat transcript |
| `GET` | `/api/resumes` | List uploaded resumes |
| `POST` | `/api/resumes/upload` | Upload and parse a resume |
| `DELETE` | `/api/resumes/{id}` | Delete a resume |
| `POST` | `/api/resumes/match` | Match resumes against a job description |
| `POST` | `/telegram/webhook` | Telegram bot webhook (internal) |
| `GET` | `/health` | Server health check |

---

## Telegram Bot Setup

**1. Create a bot** via [@BotFather](https://t.me/BotFather) — send `/newbot`, follow the prompts, and copy your bot token.

**2. Add to `.env`:**
```env
TELEGRAM_BOT_TOKEN=your_token_here
```

**3. Add source documents** — drop your PDF(s) into `data/bot_documents/`. They are auto-indexed on every server startup.

**4. Start the server and expose it with [ngrok](https://ngrok.com):**
```powershell
# Terminal 1
uvicorn main:app --reload --port 8000

# Terminal 2
ngrok http 8000
```

**5. Register the webhook** (run once per ngrok session):
```powershell
$token = "your_bot_token"
$url   = "https://your-ngrok-url.ngrok-free.app/telegram/webhook"
Invoke-RestMethod `
  -Uri "https://api.telegram.org/bot$token/setWebhook" `
  -Method POST `
  -Body (@{url=$url} | ConvertTo-Json) `
  -ContentType "application/json"
```

**6.** Open your bot in Telegram, send `/start`, and ask a question.

---

## Testing

```bash
# Fast unit tests only — no Groq API calls (~45s)
pytest -m unit

# Full suite with coverage report (~97s)
pytest --cov --cov-report=term-missing

# Skip slow tests (live LLM calls)
pytest -m "not slow"

# Run a specific module
pytest -m ingestion
pytest -m retrieval
pytest -m memory
```

**28/28 tests passing · 87% branch coverage**

---

## Docker

```bash
# Build
docker build -t docchat:latest .

# Run
docker run -d \
  --name docchat \
  -p 8000:8000 \
  --env-file .env \
  -v "${PWD}/data:/app/data" \
  docchat:latest
```

See `DOCKER_README.md` for full details including WSL2 setup on Windows.

---

## Deployment (Render free tier)

The Telegram bot can be deployed to Render's free tier as an always-on web
service. `render.yaml` + `DEPLOYMENT.md` are the source of truth for the
full walkthrough; the two things that differ from local runs:

- **Native Python runtime, not Docker** — Render builds with
  `pip install -r requirements.txt` and starts with
  `uvicorn main:app --host 0.0.0.0 --port $PORT`.
- **`ENABLE_RERANKER=false`** — the free tier has 512MB RAM. The cross-encoder
  re-ranker pulls in torch + sentence-transformers (~500MB extra RSS), so it
  stays **off** there and retrieval returns the RRF-fused results directly
  (via the fastembed/ONNX embedder, which alone sits well under the limit).
  Set it back to `true` on any machine with ~1GB+ free RAM to get re-ranked
  results.

Source documents for the bot live in `data/bot_documents/` (git-tracked) and
are re-ingested on every cold start — add your PDFs there before deploying.

---

## Performance

Measured on a standard laptop — 8GB RAM, integrated GPU, no dedicated hardware required:

| Stage | Time |
|---|---|
| Ingestion — 68KB PDF / 4 chunks | ~1.3s |
| End-to-end query | ~3.4s |
| Cross-encoder re-ranking (only when `ENABLE_RERANKER=true`) | ~92ms per pair |
| Embedding model cold start (one-time per session) | ~1–2s (fastembed/ONNX; was ~9s with sentence-transformers) |

---

## Roadmap

- [x] Render cloud deployment (always-on Telegram bot) — see `DEPLOYMENT.md`
- [ ] Multi-user authentication
- [ ] Streaming LLM responses
- [ ] Additional file types: `.txt`, `.pptx`, `.xlsx`
- [ ] Duplicate detection at the API layer

---

## License

Built for academic and internship purposes · TISS · Summer 2026
