"""
backend/api/routes/telegram.py — Telegram bot webhook endpoint

POST /telegram/webhook  ← Telegram sends every message here

How it works:
  1. Telegram sends a JSON "Update" object to this endpoint
  2. We extract the chat_id and message text
  3. chat_id is mapped to a session_id so each user gets their own
     conversation memory (uses your existing ConversationHistory)
  4. We call your existing RAGPipeline.generate_answer() — zero changes
     to any core RAG logic
  5. Answer is formatted for Telegram (markdown converted, 4096-char
     chunks, citations as plain "Source:" lines)
  6. Reply is sent back via Telegram's Bot API

Rate limiting:
  Simple in-memory per-user throttle — max 1 message per
  RATE_LIMIT_SECONDS per chat_id. Protects your Groq free-tier
  tokens-per-minute budget from being exhausted by a single user
  (especially important since this bot is public).
  In-memory means limits reset on server restart — fine for this scale.

The RAGPipeline singleton is shared with the main /api/chat route,
so the embedding model and cross-encoder are only loaded once in
memory even though two different "frontends" (React UI + Telegram)
are both using the same backend.
"""

from __future__ import annotations
import os
import re
import time
import httpx

from fastapi import APIRouter, Request, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from backend.core.logging import logger
from backend.core.config import settings
from backend.startup_ingest import run_startup_ingest

router = APIRouter(tags=["telegram"])

# ── Config ────────────────────────────────────────────────────────────────────

def _get_token() -> str:
    # Read through settings (pydantic-settings) which already loads .env
    # correctly, rather than os.environ which doesn't see .env values
    return getattr(settings, "telegram_bot_token", "") or os.environ.get("TELEGRAM_BOT_TOKEN", "")

def _get_api_base() -> str:
    return f"https://api.telegram.org/bot{_get_token()}"

# How long a user must wait between messages (seconds).
# Keeps one enthusiastic user from exhausting your Groq free-tier TPM.
RATE_LIMIT_SECONDS = 10

# Max characters Telegram allows per message.
TELEGRAM_MAX_CHARS = 4096

# The user_id used when calling RAGPipeline — matches your existing
# single-user convention throughout the codebase.
BOT_USER_ID = "default_user"

# Greeting shown when a user sends /start
START_MESSAGE = (
    "👋 Hi! I'm a RAG-powered assistant.\n\n"
    "Ask me any question about the loaded documents and I'll do my "
    "best to answer with source citations.\n\n"
    "Just type your question and send it."
)

# ── In-memory rate limit store ────────────────────────────────────────────────
# { chat_id: last_message_unix_timestamp }
_last_seen: dict[int, float] = {}

# ── Lazy pipeline singleton ───────────────────────────────────────────────────
# Shared with /api/chat — import lazily so the module loads even before
# the pipeline is ready, and the 9s model cold-start only happens once.
_pipeline = None

def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        from backend.llm.pipeline import RAGPipeline
        logger.info("Telegram: initialising RAGPipeline...")
        _pipeline = RAGPipeline()
        logger.info("Telegram: RAGPipeline ready")
    return _pipeline

# ── Telegram API helpers ──────────────────────────────────────────────────────

async def _send_message(chat_id: int, text: str, parse_mode: str = "HTML") -> None:
    """
    Send a message to a Telegram chat. Automatically splits into multiple
    messages if the text exceeds Telegram's 4096-character limit.
    Uses httpx (async) so we don't block the FastAPI event loop while
    waiting for Telegram's API response.
    """
    chunks = _split_message(text)
    async with httpx.AsyncClient(timeout=15) as client:
        for chunk in chunks:
            payload = {
                "chat_id":    chat_id,
                "text":       chunk,
                "parse_mode": parse_mode,
            }
            r = await client.post(f"{_get_api_base()}/sendMessage", json=payload)
            if r.status_code != 200:
                logger.warning(
                    f"Telegram sendMessage returned {r.status_code}: {r.text[:200]}"
                )

async def _send_typing(chat_id: int) -> None:
    """Show the 'typing...' indicator while the pipeline runs."""
    async with httpx.AsyncClient(timeout=5) as client:
        await client.post(
            f"{_get_api_base()}/sendChatAction",
            json={"chat_id": chat_id, "action": "typing"},
        )

# ── Text formatting ───────────────────────────────────────────────────────────

def _markdown_to_telegram_html(text: str) -> str:
    """
    Convert the LLM's markdown output to Telegram's supported HTML subset.
    Telegram only supports: <b>, <i>, <u>, <code>, <pre>, <a>.
    Everything else (headers, horizontal rules, complex tables) is stripped
    or flattened to plain text, since Telegram will reject or silently drop
    unsupported tags.
    """
    # Bold: **text** or __text__ → <b>text</b>
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'__(.+?)__',     r'<b>\1</b>', text)

    # Italic: *text* or _text_ → <i>text</i>
    text = re.sub(r'(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)', r'<i>\1</i>', text)
    text = re.sub(r'(?<!_)_(?!_)(.+?)(?<!_)_(?!_)',       r'<i>\1</i>', text)

    # Inline code: `text` → <code>text</code>
    text = re.sub(r'`(.+?)`', r'<code>\1</code>', text)

    # Code blocks: ```...``` → <pre>...</pre>
    text = re.sub(r'```[\w]*\n?(.*?)```', r'<pre>\1</pre>', text, flags=re.DOTALL)

    # Headers: ## Title → <b>Title</b> (Telegram has no heading concept)
    text = re.sub(r'^#{1,6}\s+(.+)$', r'<b>\1</b>', text, flags=re.MULTILINE)

    # Horizontal rules — just remove them
    text = re.sub(r'^-{3,}$', '', text, flags=re.MULTILINE)

    # Escape any bare < and > that aren't part of our tags, to avoid
    # Telegram's HTML parser choking on them.
    # (Do this carefully — only escape angle brackets that aren't our tags)
    # Simple approach: only our own known tags are safe; everything else
    # that slipped through gets escaped.
    safe_tags = {'b', 'i', 'u', 'code', 'pre', 'a', '/b', '/i', '/u',
                 '/code', '/pre', '/a'}
    def escape_stray_tags(m):
        tag = m.group(1)
        if tag.lower().rstrip('/') in safe_tags or tag.lower() in safe_tags:
            return m.group(0)
        return f'&lt;{tag}&gt;'
    text = re.sub(r'<(/?\w+(?:\s[^>]*)?)>', escape_stray_tags, text)

    return text.strip()


def _format_citations(citations: list) -> str:
    """
    Format the citation list as plain readable text for Telegram.
    Example:
        📎 Sources:
        [1] report.pdf — Page 4
        [2] handbook.docx — Page 12
    """
    if not citations:
        return ""
    lines = ["\n\n📎 <b>Sources:</b>"]
    for c in citations:
        page = f" — Page {c['page_number']}" if c.get('page_number') else ""
        lines.append(f"[{c['index']}] {c['filename']}{page}")
    return "\n".join(lines)


def _split_message(text: str) -> list[str]:
    """
    Split a long message into chunks of at most TELEGRAM_MAX_CHARS,
    breaking on newlines where possible so we don't cut mid-sentence.
    """
    if len(text) <= TELEGRAM_MAX_CHARS:
        return [text]

    chunks = []
    while text:
        if len(text) <= TELEGRAM_MAX_CHARS:
            chunks.append(text)
            break
        # Try to break at a newline within the limit
        split_at = text.rfind('\n', 0, TELEGRAM_MAX_CHARS)
        if split_at == -1:
            split_at = TELEGRAM_MAX_CHARS
        chunks.append(text[:split_at].strip())
        text = text[split_at:].strip()
    return [c for c in chunks if c]

# ── Webhook route ─────────────────────────────────────────────────────────────

@router.post("/telegram/webhook")
async def telegram_webhook(request: Request):
    """
    Telegram calls this endpoint for every update (message, command, etc.)
    directed at your bot.

    Always returns HTTP 200 immediately — Telegram re-sends if it gets
    anything other than 200, so returning an error code would cause a
    storm of duplicate deliveries.
    """
    if not _get_token():
        logger.error("TELEGRAM_BOT_TOKEN not set — webhook will not function")
        return JSONResponse({"ok": True})

    try:
        update = await request.json()
    except Exception:
        return JSONResponse({"ok": True})

    # Telegram sends many update types (edited messages, polls, etc.)
    # We only handle plain text messages for now.
    message = update.get("message")
    if not message:
        return JSONResponse({"ok": True})

    chat_id = message.get("chat", {}).get("id")
    text    = (message.get("text") or "").strip()

    if not chat_id or not text:
        return JSONResponse({"ok": True})

    # ── /start command ────────────────────────────────────────────────────
    if text.startswith("/start"):
        await _send_message(chat_id, START_MESSAGE)
        return JSONResponse({"ok": True})

    # ── /help command ─────────────────────────────────────────────────────
    if text.startswith("/help"):
        await _send_message(
            chat_id,
            "Just type any question and I'll search the loaded documents for you.\n\n"
            "Each answer includes source citations so you can verify what I found.",
        )
        return JSONResponse({"ok": True})

    # ── Rate limiting ─────────────────────────────────────────────────────
    now = time.time()
    last = _last_seen.get(chat_id, 0)
    if now - last < RATE_LIMIT_SECONDS:
        wait = int(RATE_LIMIT_SECONDS - (now - last)) + 1
        await _send_message(
            chat_id,
            f"⏳ Please wait {wait} seconds before sending another message."
        )
        return JSONResponse({"ok": True})
    _last_seen[chat_id] = now

    # ── Show typing indicator ─────────────────────────────────────────────
    await _send_typing(chat_id)

    # ── Call the RAG pipeline ─────────────────────────────────────────────
    # Each Telegram chat_id becomes its own session_id — this gives every
    # user their own conversation memory using your existing history system,
    # with no changes to ConversationHistory or the pipeline.
    session_id = f"telegram-{chat_id}"

    try:
        await run_in_threadpool(run_startup_ingest)
        pipeline = _get_pipeline()
        response = pipeline.generate_answer(
            query=      text,
            user_id=    BOT_USER_ID,
            session_id= session_id,
            document_ids=None,   # search across all pre-loaded documents
        )
    except Exception as e:
        logger.error(f"Telegram: pipeline error for chat {chat_id}: {e}")
        await _send_message(
            chat_id,
            "⚠️ Something went wrong on my end. Please try again in a moment."
        )
        return JSONResponse({"ok": True})

    # ── Format and send the answer ────────────────────────────────────────
    if response.is_no_context:
        reply = (
            "🔍 I couldn't find anything relevant in the loaded documents "
            "to answer that question. Try rephrasing, or ask something else."
        )
    elif response.is_error:
        reply = "⚠️ I had trouble generating a response. Please try again."
    else:
        body   = _markdown_to_telegram_html(response.answer)
        footer = _format_citations(
            [c.as_dict() for c in response.citations]
        )
        thin_notice = (
            "\n\n<i>⚠️ Limited context — this answer may be incomplete.</i>"
            if response.is_thin_context else ""
        )
        reply = body + thin_notice + footer

    await _send_message(chat_id, reply)
    logger.info(
        f"Telegram: answered chat_id={chat_id} "
        f"({'no context' if response.is_no_context else 'ok'})"
    )

    return JSONResponse({"ok": True})


# ── Webhook registration helper ───────────────────────────────────────────────
# Called once during deployment setup (or manually) to tell Telegram
# where to send updates. Not a route — a utility you call from a
# setup script or startup event.

async def register_webhook(public_url: str) -> dict:
    """
    Tell Telegram to send all updates for this bot to public_url.
    Call this once after deploying, or whenever your URL changes.

    Usage (from a Python script or FastAPI startup event):
        import asyncio
        from backend.api.routes.telegram import register_webhook
        asyncio.run(register_webhook("https://your-app.onrender.com"))
    """
    webhook_url = f"{public_url.rstrip('/')}/telegram/webhook"
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.post(
            f"{_get_api_base()}/setWebhook",
            json={"url": webhook_url, "drop_pending_updates": True},
        )
        result = r.json()
        if result.get("ok"):
            logger.info(f"Telegram webhook registered: {webhook_url}")
        else:
            logger.error(f"Telegram webhook registration failed: {result}")
        return result
