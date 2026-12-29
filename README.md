<div align="center">

  <!-- Animated Hero Banner -->
  <a href="https://docchat-rag-woad.vercel.app">
    <img src="assets/hero-banner.gif" alt="DocChat — Hybrid RAG Assistant + Telegram Bot Extension" width="100%" />
  </a>

  <br /><br />

  <!-- Badges -->
  <p>
    <a href="https://docchat-rag-woad.vercel.app">
      <img src="https://img.shields.io/badge/LIVE_DEMO-docchat--rag--woad.vercel.app-10B981?style=for-the-badge&logo=vercel&logoColor=white" alt="Live Demo on Vercel" />
    </a>
    <a href="https://github.com/ChetanRaj13/DOC-CHAT_RAG-Chat-Bot">
      <img src="https://img.shields.io/badge/Tests-28%2F28_Passing-10B981?style=for-the-badge&logo=pytest&logoColor=white" alt="28/28 Tests Passing" />
    </a>
    <a href="#testing">
      <img src="https://img.shields.io/badge/Coverage-87%25-22D3EE?style=for-the-badge" alt="87% Code Coverage" />
    </a>
    <a href="#telegram-bot-extension">
      <img src="https://img.shields.io/badge/Telegram_Bot-Webhook_Ready-2AABEE?style=for-the-badge&logo=telegram&logoColor=white" alt="Telegram Bot Extension" />
    </a>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.11_%7C_3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
    <img src="https://img.shields.io/badge/ChromaDB-0.5.15-6366F1?style=flat-square" alt="ChromaDB" />
    <img src="https://img.shields.io/badge/Groq-openai%2Fgpt--oss--120b-F59E0B?style=flat-square" alt="Groq LLM" />
    <img src="https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2_(ONNX)-22D3EE?style=flat-square" alt="Embeddings" />
    <img src="https://img.shields.io/badge/React_18-CDN_(No_Build)-61DAFB?style=flat-square&logo=react&logoColor=black" alt="React 18" />
    <img src="https://img.shields.io/badge/SQLite-SQLAlchemy_2.0-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite" />
    <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker" />
  </p>

  <p>
    <strong>An AI-powered document intelligence system built from scratch using a custom Hybrid RAG pipeline, a zero-build React 18 interface, and a production Telegram Bot webhook extension.</strong>
  </p>

  <p>
    <a href="https://docchat-rag-woad.vercel.app"><strong>🚀 Try Live App</strong></a> ·
    <a href="#-hybrid-rag-pipeline"><strong>RAG Pipeline</strong></a> ·
    <a href="#-telegram-bot-extension"><strong>Telegram Bot</strong></a> ·
    <a href="#-system-architecture"><strong>Architecture</strong></a> ·
    <a href="#-quick-start"><strong>Quick Start</strong></a> ·
    <a href="#-key-learnings"><strong>Key Learnings</strong></a>
  </p>

</div>

---

## 🎯 Project Objective

**DocChat** is a fully functional, locally and cloud-deployable AI document intelligence tool that lets users upload **PDF** and **DOCX** files and ask natural-language questions — receiving **cited, context-grounded answers** powered by a custom **Retrieval-Augmented Generation (RAG)** pipeline.

> **Goal:** Build a production-quality internal document Q&A system using open-source AI components — without relying on external APIs for document storage or vector search — and extend it to **Telegram** so users can query loaded documents directly from a real-world messaging platform.

Developed during the **TISS Summer Internship at Cello World Limited** by **Chetan Raj** (Project Guide: **Karan Bhatt**).

---

## ✨ What Was Built

### 1 · DocChat — Custom Hybrid RAG Model
- **Modular 9-Section Backend:** Cleanly architected end-to-end pipeline (`environment → parsing → vector DB → retrieval → LLM → memory → API → testing → frontend`).
- **Hybrid Retrieval Pipeline:** Combines **dense semantic embeddings** (`all-MiniLM-L6-v2` via ONNX Runtime) with **BM25 keyword search**, fused via **Reciprocal Rank Fusion (RRF, `k = 60`)**, and optionally refined with a **cross-encoder re-ranker** (`ms-marco-MiniLM-L-6-v2`).
- **Groq LLM Integration:** Powered by `openai/gpt-oss-120b` with structured prompt templates, thin-context warnings, and a hard short-circuit when no relevant chunks are found to prevent hallucination.
- **Persistent Conversation Memory:** SQLite-backed session history via SQLAlchemy, retaining the last *N* turns per session for multi-turn follow-up questions.
- **FastAPI REST API:** Clean route groups covering **documents**, **chat**, and **sessions** (plus public read-only share links and `/health`), serving the SPA alongside the API on a single port.
- **Production React 18 UI (Zero Build Step):** Single-file CDN-based React 18 interface (`Babel Standalone`, `marked.js`, `DOMPurify`) with drag-and-drop upload, per-stage ingestion progress, Markdown rendering, clickable inline citations, starred chats, search/rename/delete, and public share links.
- **Tested & Measured:** **28/28 unit & integration tests passing** with **87% branch coverage** (`pytest` + `coverage.py`).

### 2 · Telegram Bot Extension
- **Webhook Integration (`backend/api/routes/telegram.py`):** Receives Telegram `POST` updates and routes natural-language queries directly through the shared `RAGPipeline` singleton — no duplicated logic or extra model memory.
- **Production Guards:** Per-`chat_id` **10-second rate limiting**, `/start` & `/help` commands, **Markdown → Telegram HTML** conversion (escaping stray tags safely), and **automatic message splitting** for replies exceeding Telegram's **4,096-character** limit.
- **Per-User Memory:** Maps each Telegram chat to `session_id = telegram-{chat_id}` so every user gets isolated multi-turn conversation memory.
- **Cold-Start Auto-Ingestion (`backend/startup_ingest.py`):** Checks ChromaDB on startup (or lazily on first request in serverless environments); if empty, automatically ingests all source PDFs/DOCXes from `data/bot_documents/` — purpose-built for ephemeral cloud platforms (Vercel `/tmp` & Render free tier).
- **Local Testing via ngrok:** Exposed local FastAPI server over HTTPS and registered the bot via Telegram's `setWebhook` API.

---

## 🔄 Hybrid RAG Pipeline

<div align="center">
  <img src="assets/rag-pipeline.gif" alt="Animated Hybrid RAG Pipeline" width="100%" />
</div>

<br />

| Stage | Component | What Happens |
| :---: | :--- | :--- |
| **01** | **Parse** | Extracts clean text & page metadata from PDF (`PyMuPDF`) and DOCX (`python-docx`) |
| **02** | **Clean & Chunk** | Normalizes text and splits into overlapping chunks (`800` chars · `200` overlap) |
| **03** | **Embed** | Computes 384-dim vectors locally via `all-MiniLM-L6-v2` on ONNX Runtime (`fastembed`) |
| **04** | **Dual Retrieve** | Runs parallel **Dense Search** (ChromaDB cosine) + **Keyword Search** (BM25), top 20 each |
| **05** | **RRF Fusion** | Merges both ranked lists by rank position using Reciprocal Rank Fusion (`k = 60`) |
| **06** | **Re-Rank** *(optional)* | Cross-encoder (`ms-marco-MiniLM-L-6-v2`) scores `(query, chunk)` pairs directly (top 20 → top 5) |
| **07** | **Generate & Cite** | Groq (`openai/gpt-oss-120b`) generates a grounded Markdown answer with numbered page citations |

> **Why `ENABLE_RERANKER` is toggleable:** On local machines (`≥ 1 GB` free RAM), set `ENABLE_RERANKER=true` for maximum cross-encoder precision. On memory-constrained free tiers (`512 MB`), set `ENABLE_RERANKER=false` so PyTorch/sentence-transformers are never imported — the ONNX embedder alone keeps the process lean while serving RRF-fused results.

---

## 📱 Telegram Bot Extension

<div align="center">
  <img src="assets/telegram-flow.gif" alt="Animated Telegram Bot Extension Flow" width="100%" />
</div>

<br />

<div align="center">

```mermaid
sequenceDiagram
    autonumber
    participant U as Telegram User
    participant T as Telegram Bot API
    participant W as FastAPI (/telegram/webhook)
    participant I as startup_ingest.py
    participant R as RAGPipeline Singleton
    participant G as Groq LLM (gpt-oss-120b)

    U->>T: Sends question
    T->>W: POST Update JSON
    W-->>T: Check /start, /help & 10s rate limit
    W->>I: Ensure data/bot_documents/ indexed
    W->>T: sendChatAction("typing")
    W->>R: generate_answer(query, session="telegram-{chat_id}")
    R->>G: Structured prompt + retrieved chunks
    G-->>R: Grounded answer + citations
    R-->>W: RAGResponse
    W->>W: Markdown → Telegram HTML & split (≤4,096 chars)
    W->>T: sendMessage(chat_id, html_chunks)
    T-->>U: Cited reply in Telegram
    W-->>T: HTTP 200 {"ok": true}
```

</div>

### Register the Webhook
Point your Telegram bot at the live **Vercel** deployment (or your ngrok URL during local dev):

```bash
# Replace <YOUR_BOT_TOKEN> with your token from @BotFather
curl "https://api.telegram.org/bot<YOUR_BOT_TOKEN>/setWebhook?url=https://docchat-rag-woad.vercel.app/telegram/webhook&drop_pending_updates=true"
```

Expected response:
```json
{"ok":true,"result":true,"description":"Webhook was set"}
```

---

## 🏗️ System Architecture

<div align="center">
  <img src="assets/architecture.png" alt="DocChat System Architecture" width="100%" />
</div>

---

## 📊 Engineering Scorecard & Benchmarks

<div align="center">
  <img src="assets/metrics-dashboard.png" alt="Engineering Scorecard and Benchmarks" width="100%" />
</div>

<br />

| Challenge (from Internship) | How It Was Solved |
| :--- | :--- |
| **8 GB RAM · No Dedicated GPU** | Singleton pattern + lazy model loading + switched embedder to `fastembed` (ONNX Runtime, ~30 MB import vs ~540 MB PyTorch) |
| **Ephemeral Cloud Storage** | Versioned `data/bot_documents/` auto-ingested on cold start (`startup_ingest.py`) — thread-safe & idempotent |
| **Serverless 30s Init Limit (Vercel)** | Deferred cold-start ingestion lazily into first request (`/api/documents`, `/api/chat`, `/telegram/webhook`) so `/` & `/health` respond in `<1s` |
| **LLM Hallucination Risk** | Strict grounding prompt template, numbered source citations, thin-context warnings, and no-context short-circuit |

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & API** | Python 3.11 / 3.12 · FastAPI · Uvicorn · `pydantic-settings` · Loguru |
| **Embeddings** | `all-MiniLM-L6-v2` via `fastembed` / ONNX Runtime (local CPU, free) |
| **Vector Database** | ChromaDB `0.5.15` (persistent cosine index, `/tmp` on serverless) |
| **Hybrid Retrieval** | `rank-bm25` · Reciprocal Rank Fusion (`k = 60`) · Cross-Encoder (`ms-marco-MiniLM-L-6-v2`, optional) |
| **LLM Generation** | Groq API (`openai/gpt-oss-120b`) with retry & exponential backoff |
| **Memory & Registry** | SQLite via SQLAlchemy `2.0` (`documents`, `conversation_turns`, `chat_sessions`) |
| **Document Parsing** | PyMuPDF (`fitz`) for PDF · `python-docx` for DOCX |
| **Web Frontend** | React 18 (CDN) · Babel Standalone · `marked.js` · `DOMPurify` (zero Node.js build) |
| **Telegram Extension** | FastAPI webhook (`POST /telegram/webhook`) · `httpx` async client · ngrok |
| **Testing & Quality** | `pytest` · `pytest-asyncio` · `coverage.py` (**28/28 passing · 87% coverage**) |
| **Deployment** | Vercel (live) · Render Free Tier (`render.yaml`) · Docker (`Dockerfile`) |

---

## 🧠 Key Learnings

<details>
<summary><strong>📌 DocChat & Core AI Engineering Learnings (Click to expand)</strong></summary>

- **RAG Architecture:** Embedding pipeline → vector retrieval → context injection → LLM generation; grounding answers strictly in retrieved chunks dramatically reduces hallucination.
- **Hybrid Retrieval:** BM25 excels at exact keywords and acronyms; dense embeddings capture semantic intent; **Reciprocal Rank Fusion (RRF)** combines ranked lists from both without scale mismatch — outperforming either alone.
- **Cross-Encoder Re-ranking:** Scoring `(query, chunk)` pairs jointly captures token-level cross-attention that bi-encoder cosine similarity misses, trading moderate CPU latency for higher precision.
- **FastAPI SPA Serving:** Returning `frontend/index.html` alongside `/api/*` routes delivers zero-CORS simplicity for local and intranet deployments.
- **Vector Databases (ChromaDB):** Representing documents as dense embeddings enables semantic similarity search instead of rigid keyword lookup.
- **Transformers:** Self-attention, multi-head attention, and positional encoding power both the embedding models and the LLM backing DocChat.
- **Model Context Protocol (MCP):** Learned how MCP standardizes tool and data-source discovery between AI models and external systems.

</details>

<details>
<summary><strong>📌 Telegram Bot & Cloud Deployment Learnings (Click to expand)</strong></summary>

- **Telegram Webhook Model:** Push-based `POST` delivery to an HTTPS endpoint is far more efficient and production-ready than long polling.
- **Ephemeral Deployment Patterns:** Serverless and free-tier hosts (Vercel, Render) wipe local disk on restart — auto-ingesting from a versioned `data/bot_documents/` folder keeps deployments stateless and self-healing.
- **In-Process Rate Limiting:** A Python dictionary keyed by `chat_id` is clean for single-instance setups, but horizontally scaled deployments require Redis or a shared external store.
- **HTTP Semantics (`405` vs `404`):** A webhook pointed at the wrong HTTP method returns `405 Method Not Allowed`, whereas a wrong path returns `404 Not Found` — crucial when debugging webhook integrations.

</details>

---

## 🚀 Quick Start

### 1 · Clone & install

```bash
git clone https://github.com/ChetanRaj13/DOC-CHAT_RAG-Chat-Bot.git
cd DOC-CHAT_RAG-Chat-Bot

# Windows
py -3.11 -m venv venv
venv\Scripts\activate

# macOS / Linux
python3.11 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

### 2 · Configure `.env`

```bash
cp .env.example .env
```

```env
GROQ_API_KEY=your_groq_api_key_here              # Free key at https://console.groq.com
TELEGRAM_BOT_TOKEN=your_telegram_bot_token_here  # Optional — from @BotFather
ENABLE_RERANKER=true                             # Set false on RAM-constrained hosts
```

### 3 · Run locally

```bash
uvicorn main:app --reload --port 8000
```

- **Web App:** `http://127.0.0.1:8000`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

<details>
<summary><strong>📡 API Reference (DocChat + Telegram)</strong></summary>

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/documents` | List indexed documents |
| `POST` | `/api/documents/upload` | Upload & ingest a PDF or DOCX |
| `DELETE` | `/api/documents/{id}` | Delete a document from SQLite & ChromaDB |
| `POST` | `/api/chat` | Ask a question, receive grounded answer + citations |
| `GET` | `/api/sessions` | List recent chats (`?starred=true` for pinned) |
| `GET` | `/api/sessions/{id}` | Fetch full session transcript |
| `PATCH` | `/api/sessions/{id}` | Rename a chat session |
| `PATCH` | `/api/sessions/{id}/star` | Star or unstar a chat |
| `POST` | `/api/sessions/{id}/share` | Generate a public read-only share link |
| `DELETE` | `/api/sessions/{id}` | Delete a chat and its history |
| `GET` | `/api/share/{token}` | View a shared read-only transcript |
| `POST` | `/telegram/webhook` | Receive Telegram Bot API updates |
| `GET` | `/health` | Server health check |

</details>

<details>
<summary><strong>🗂️ Project Structure</strong></summary>

```text
DOC-CHAT_RAG-Chat-Bot/
├── main.py                          # FastAPI entry point (serves SPA + API + webhook)
├── vercel.json                      # Vercel Python serverless configuration
├── render.yaml / DEPLOYMENT.md      # Render free-tier deployment guide
├── Dockerfile / DOCKER_README.md    # Containerized local deployment
├── requirements.txt
├── .coveragerc / pytest.ini         # Testing & coverage configuration
│
├── assets/                          # README animated GIFs & architecture visuals
│   ├── hero-banner.gif
│   ├── rag-pipeline.gif
│   ├── telegram-flow.gif
│   ├── architecture.png
│   └── metrics-dashboard.png
│
├── backend/
│   ├── core/                        # Pydantic config (/tmp-aware on Vercel) & Loguru logging
│   ├── ingestion/                   # Cleaner, chunker, PDF (PyMuPDF) & DOCX parsers
│   ├── embeddings/                  # fastembed ONNX singleton (all-MiniLM-L6-v2)
│   ├── vectorstore/                 # ChromaDB client & ingestion orchestrator
│   ├── retrieval/                   # Hybrid retriever, BM25, RRF (k=60), optional reranker, citations
│   ├── llm/                         # RAGPipeline, Groq client (retry/backoff), prompt builder
│   ├── memory/                      # SQLAlchemy models, SQLite DB, history/documents/sessions registries
│   ├── api/routes/                  # documents.py, chat.py, sessions.py, telegram.py
│   └── startup_ingest.py            # Thread-safe cold-start auto-ingest from data/bot_documents/
│
├── frontend/
│   └── index.html                   # Single-file React 18 UI (CDN, no build step)
│
├── data/
│   └── bot_documents/               # Pre-loaded PDF/DOCX sources for Telegram & cold starts
│
└── tests/                           # 28 unit & integration tests (87% branch coverage)
```

</details>

<details>
<summary><strong>🧪 Testing</strong></summary>

```bash
pytest -m unit                           # Fast unit tests (no live LLM calls)
pytest --cov --cov-report=term-missing   # Full suite + branch coverage report
pytest -m "not slow"                     # Skip live Groq integration tests
```

</details>

<details>
<summary><strong>☁️ Deployment (Vercel, Render & Docker)</strong></summary>

- **Vercel (Live):** Deployed automatically from `main` at **[https://docchat-rag-woad.vercel.app](https://docchat-rag-woad.vercel.app)** using Python 3.12 Fluid Compute, `/tmp` ephemeral storage, `ENABLE_RERANKER=false`, and lazy thread-safe cold-start ingestion (`maxDuration: 300`).
- **Render Free Tier:** Native Python build via [render.yaml](render.yaml) — see full walkthrough in [DEPLOYMENT.md](DEPLOYMENT.md).
- **Docker:** `docker build -t docchat:latest . && docker run -p 8000:8000 --env-file .env -v "${PWD}/data:/app/data" docchat:latest` — see [DOCKER_README.md](DOCKER_README.md).

</details>

---

<div align="center">

  ### 🌐 Live Deployment
  **[https://docchat-rag-woad.vercel.app](https://docchat-rag-woad.vercel.app)**

  <br />

  <sub>
    Built by <strong>Chetan Raj</strong> · Project Guide: <strong>Karan Bhatt</strong><br />
    <strong>TISS</strong> · Summer Internship at <strong>Cello World Limited</strong> · 2026
  </sub>

</div>
