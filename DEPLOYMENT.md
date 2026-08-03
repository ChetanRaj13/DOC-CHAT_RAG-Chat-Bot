# Deploying DocChat to Render.com (free tier)

This guide walks through deploying the Telegram-bot RAG backend to Render's
**free web-service tier** — the "native Python" runtime (pip + uvicorn), **not**
Docker. The `Dockerfile` in this repo is for local Docker Desktop use only
(see `DOCKER_README.md`); Render does not use it.

Everything here can be done from the Render dashboard in ~10 minutes.

---

## 0. Before you start — two things you must do yourself

1. **Add your source PDFs/DOCXes.** Put them in:
   `data/bot_documents/` (e.g. `data/bot_documents/my_manual.pdf`).
   The Telegram bot has no one to click "upload" — it ingests every file in
   this folder automatically at startup (`backend/startup_ingest.py`). Without
   them, the bot boots but has **no documents indexed**, so every query
   returns "no context found". The folder is git-tracked (`.gitkeep`), so your
   files ride along when you push.

2. **Have your two secret values ready:**
   - `GROQ_API_KEY` — from https://console.groq.com (the LLM provider).
   - `TELEGRAM_BOT_TOKEN` — from @BotFather in Telegram (the bot token).

---

## 1. Create the service and connect your repo

1. Go to https://dashboard.render.com and sign in.
2. Click **New → Blueprint** (recommended — Render reads the `render.yaml`
   already in this repo and pre-fills everything below), **or** **New → Web
   Service** (manual — same values, you type them in).
3. Connect GitHub and pick the repo
   `ChetanRaj13/DOC-CHAT_RAG-Chat-Bot`, branch `main`.
4. If using Blueprint, Render will ask you to fill in the `sync: false`
   env vars (GROQ_API_KEY and TELEGRAM_BOT_TOKEN) — enter your real values.
   Don't start the deploy yet.

---

## 2. Verify the settings (manual service: fill these in)

| Setting | Value |
|---|---|
| **Name** | `docchat-rag` (anything) |
| **Runtime** | **Python** (NOT "Docker") |
| **Region** | Oregon (or your nearest) |
| **Branch** | `main` |
| **Python version** | **3.11.9** (Render's default is 3.14.x — the pinned wheels need 3.11; the repo ships a `.python-version` file that sets this) |
| **Build command** | `pip install -r requirements.txt` |
| **Start command** | `uvicorn main:app --host 0.0.0.0 --port $PORT` |
| **Health check path** | `/health` |
| **Plan** | **Free** |

> `$PORT` is injected by Render — no code change needed in `main.py`.

### Environment variables (tab "Environment")

| Key | Value |
|---|---|
| `GROQ_API_KEY` | your real key |
| `TELEGRAM_BOT_TOKEN` | your real bot token |
| `ENABLE_RERANKER` | **`false`** — MUST stay false on the free tier |

**Why `ENABLE_RERANKER=false`?** The free tier is capped at 512 MB RAM. The
cross-encoder re-ranker pulls in torch + sentence-transformers (~500 MB extra
RSS), which would OOM-kill the service before it even boots. The embedder
already runs via fastembed/ONNX (~90 MB, same all-MiniLM-L6-v2 model), so with
the re-ranker off the whole process sits at roughly **~350 MB** — safe. If you
ever move to a paid tier with ≥1 GB, set `ENABLE_RERANKER=true` (the default)
to get re-ranked results back.

---

## 3. Deploy

1. Click **Create Web Service** / **Apply** (for a Blueprint).
2. Watch the deploy logs. First build takes ~5–8 min (pip installs ~150
   packages). Watch for:
   - ❌ `ERROR: Could not find a version that satisfies the requirement...`
     → almost always the Python version. Set it to 3.11.9 and redeploy.
   - ✅ `Uvicorn running on http://0.0.0.0:10000` and the health check
     going **green**.
3. You now have a live URL, e.g. `https://docchat-rag.onrender.com`.

Verify it's alive in your browser:
```
https://docchat-rag.onrender.com/health        → {"status":"ok","service":"docchat"}
```

---

## 4. Point Telegram at the bot webhook

Telegram pushes each message to your app. Register the webhook once with a
`curl` (or open the URL in a browser) — it uses your real bot token:

```
https://api.telegram.org/bot<YOUR_BOT_TOKEN>/setWebhook?url=https://docchat-rag.onrender.com/telegram/webhook&drop_pending_updates=true
```

Expected response (success):
```json
{"ok":true,"result":true,"description":"Webhook was set"}
```

If it returns `404` for the webhook URL, the app isn't up yet — retry after
the health check is green.

Send your bot a message in Telegram. It should answer from your documents.
If it says it has no context, double-check **step 0** — the PDFs weren't in
`data/bot_documents/`, so nothing was indexed.

---

## 5. Keep it awake (optional but recommended)

Render's free tier **sleeps after 15 minutes with no traffic**, and cold-starts
take ~30–60 s (plus a few seconds to re-ingest your PDFs each wake — expected,
since free-tier disk isn't persistent).

A free uptime monitor that pings `/health` every ~10 minutes keeps the service
warm (a "ping" is traffic, so it never sleeps). Easy option: **UptimeRobot**
(https://uptimerobot.com, free plan):
1. Create account → **Add New Monitor**.
2. Monitor type **HTTP(s)** → URL `https://docchat-rag.onrender.com/health`.
3. **Monitoring interval: 10 minutes** (the free tier sleeps after 15).
4. Save. That's it — optional alert emails if it ever goes down.

---

## 6. Updating after changes

- **Code changes:** push to `main` → Render auto-redeploys.
- **New PDFs:** add them to `data/bot_documents/`, push, redeploy. The bot
  re-ingests on cold start (idempotent — it checks what's already indexed).
- **Redeploy manually:** Render dashboard → your service → **Manual Deploy →
  Deploy latest commit** (also a good "kick it awake" trick).

---

## Troubleshooting cheat-sheet

| Symptom | Likely cause / fix |
|---|---|
| Build fails on a pip package | Python version not 3.11.9 — set it and redeploy |
| Health check red / service restarting | Out of memory — confirm `ENABLE_RERANKER=false` |
| Bot replies "no context" | No PDFs in `data/bot_documents/` (step 0) |
| Bot never replies at all | Webhook not set (step 4) or `TELEGRAM_BOT_TOKEN` wrong |
| Very slow first reply | Free tier cold start — expected; pinging /health (step 5) fixes it |
| `401` on setWebhook | Wrong bot token — get the real one from @BotFather |

---

## Architecture notes (why it's built this way)

- **Embedder:** `fastembed` (ONNX Runtime) running `all-MiniLM-L6-v2` — the
  same model as before, but without torch/transformers, which is what keeps us
  under 512 MB. `backend/embeddings/sentence_transformer.py` keeps its old
  name/API so nothing downstream changed.
- **Re-ranker:** `backend/retrieval/reranker.py` imports sentence-transformers
  **lazily** (only when instantiated), so `ENABLE_RERANKER=false` never loads
  torch at all. Local runs default it back on.
- **No persistent disk:** Render free tier wipes storage on restart, so the
  vector store + SQLite registry are rebuilt by re-ingesting
  `data/bot_documents/` on each cold start (`backend/startup_ingest.py`).
  This is deliberate — it keeps the repo small and the deploy stateless.
