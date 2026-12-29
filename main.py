"""
main.py — FastAPI application entry point (Section 9: React UI)

Serves two things on one port (localhost:8000):
  GET /          → frontend/index.html  (React app)
  /api/*         → FastAPI routes       (RAG backend)

Run with:
  uvicorn main:app --reload --port 8000

Architecture:
  React (CDN, no build step) ←→ FastAPI routes ←→ existing backend modules
  All on localhost:8000, zero CORS issues.
"""

import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from backend.api.routes import documents, chat, sessions, resumes, telegram
from backend.startup_ingest import run_startup_ingest

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="DocChat API",
    description="RAG system API — document upload, management, and chat",
    version="1.0.0",
)

# ── API routes ────────────────────────────────────────────────────────────────
app.include_router(documents.router, prefix="/api")
app.include_router(chat.router,      prefix="/api")
app.include_router(sessions.router,  prefix="/api")
app.include_router(resumes.router,   prefix="/api")
app.include_router(telegram.router)

@app.on_event("startup")
async def startup_event():
    # On Vercel, ASGI init has a 30s timeout and embedding bundled PDFs takes
    # ~32s on a cold container, so routes trigger run_startup_ingest() lazily.
    if not os.getenv("VERCEL"):
        run_startup_ingest()


# ── Serve React frontend ──────────────────────────────────────────────────────
# frontend/ contains index.html (the React app, CDN-based, no build step)
FRONTEND_DIR = Path(__file__).parent / "frontend"

@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Serve the React app at the root URL."""
    return FileResponse(FRONTEND_DIR / "index.html")

@app.get("/health")
async def health():
    """Simple health check — used by Docker and monitoring."""
    return {"status": "ok", "service": "docchat"}
