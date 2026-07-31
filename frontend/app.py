"""
frontend/app.py  —  RAG System UI (Section 7)

Layout:
  Left sidebar  → theme toggle + file upload + document list with active-doc toggles
  Main area     → chat thread with expandable citation sources

Design decisions:
  - user_id hardcoded to "default_user" (no auth yet, Section 8 concern)
  - session_id is a UUID generated once per browser session (st.session_state)
  - ingest_file() takes bytes, so we pass uploaded_file.read() directly
    (no temp file needed — avoids Windows path/permission edge cases)
  - existing_hashes=set() passed to ingest_file — duplicate detection
    bypassed at the UI layer (DocumentRegistry has no "get all hashes" method;
    ChromaDB-level dedup could be added in Section 8 if needed)
  - RAGPipeline is instantiated once at session start and cached in
    st.session_state — avoids reloading the cross-encoder model on every
    Streamlit rerun (~3-5s on CPU)
  - DocumentRegistry and pipeline are both constructed lazily on first use
  - Chat display is driven by st.session_state["messages"], a list of dicts:
      {"role": "user"|"assistant", "content": str, "citations": list[dict]|None,
       "is_thin": bool, "is_error": bool, "is_no_context": bool}
    This is display-only state; the canonical history lives in SQLite via
    ConversationHistory (already wired inside RAGPipeline.generate_answer).
  - Streamlit re-runs the entire script on every interaction; all mutable
    state lives in st.session_state to survive reruns.

Theme system:
  - st.session_state.theme = "dark" | "light", toggled by sidebar button
  - Streamlit has no st.set_theme() API — we inject a full CSS palette
    override on every rerun.  Two complete token sets are defined below.
  - Streamlit's own background/sidebar colours are overridden via
    [data-testid="stAppViewContainer"] and [data-testid="stSidebar"] selectors,
    which are stable across Streamlit 1.x.
  - The toggle button itself re-runs the script, which re-injects the new CSS.
"""

from __future__ import annotations

import sys
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st

# ── Path setup ────────────────────────────────────────────────────────────────
# Ensure the project root (parent of frontend/) is on sys.path so that
# `import backend.*` works when the script is launched from any directory.
# Streamlit is run as:  streamlit run frontend/app.py  (from project root)
# __file__ is therefore  <project_root>/frontend/app.py
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ── Backend imports ───────────────────────────────────────────────────────────
from backend.core.config import settings       # singleton
from backend.core.logging import logger        # singleton
from backend.memory.db import init_db
from backend.memory.documents import DocumentRegistry

# ── Constants ─────────────────────────────────────────────────────────────────
USER_ID        = "default_user"
APP_TITLE      = "DocChat"
MAX_UPLOAD_MB  = settings.max_file_size_mb
SUPPORTED_TYPES = ["pdf", "docx"]   # only what has parsers

# ── Page config (must be the very first Streamlit call) ───────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme token sets ──────────────────────────────────────────────────────────
# Tokens follow the "DocChat UI" design language: dark-first, glassmorphic,
# purple→cyan brand gradient, 12px corner radius, soft glow on focus states.
# Each set is a flat dict of CSS variable values injected at :root.
# Component classes reference these variables so a single token swap
# re-themes the whole UI without touching the component CSS.

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "--bg-page":          "#0D1117",
        "--bg-sidebar":       "#161B22",
        "--bg-surface-2":     "#1F2630",
        "--border-subtle":    "#2A3342",
        "--text-primary":     "#F0F6FC",
        "--text-secondary":   "#8B949E",
        "--text-caption":     "#8B949E",
        "--text-muted":       "#8B949E",
        "--primary":          "#6C5CE7",
        "--primary-light":    "#A29BFE",
        "--accent":           "#00D4FF",
        "--success":          "#2ECC71",
        "--warning":          "#F1C40F",
        "--danger":           "#FF5252",
        "--bg-user-bubble":   "linear-gradient(135deg, #6C5CE7 0%, #8C7AE6 100%)",
        "--text-user-bubble": "#F5F3FF",
        "--bg-asst-bubble":   "rgba(255, 255, 255, 0.035)",
        "--glass-border":     "rgba(255, 255, 255, 0.08)",
        "--citation-text":    "#A29BFE",
        "--flag-thin":        "#F1C40F",
        "--flag-error":       "#FF5252",
        "--empty-hint":       "#8B949E",
        "--avatar-user-bg":   "linear-gradient(135deg, #00D4FF 0%, #6C5CE7 100%)",
        "--avatar-asst-bg":   "linear-gradient(135deg, #6C5CE7 0%, #A29BFE 100%)",
    },
    "light": {
        "--bg-page":          "#F6F7FB",
        "--bg-sidebar":       "#EDEEF7",
        "--bg-surface-2":     "#FFFFFF",
        "--border-subtle":    "#DCDFEA",
        "--text-primary":     "#161B22",
        "--text-secondary":   "#5B6472",
        "--text-caption":     "#5B6472",
        "--text-muted":       "#5B6472",
        "--primary":          "#6C5CE7",
        "--primary-light":    "#8B7CF0",
        "--accent":           "#0096C7",
        "--success":          "#16A34A",
        "--warning":          "#B45309",
        "--danger":           "#DC2626",
        "--bg-user-bubble":   "linear-gradient(135deg, #6C5CE7 0%, #8C7AE6 100%)",
        "--text-user-bubble": "#FFFFFF",
        "--bg-asst-bubble":   "rgba(17, 24, 39, 0.035)",
        "--glass-border":     "rgba(17, 24, 39, 0.08)",
        "--citation-text":    "#4338CA",
        "--flag-thin":        "#B45309",
        "--flag-error":       "#DC2626",
        "--empty-hint":       "#5B6472",
        "--avatar-user-bg":   "linear-gradient(135deg, #0096C7 0%, #6C5CE7 100%)",
        "--avatar-asst-bg":   "linear-gradient(135deg, #6C5CE7 0%, #8B7CF0 100%)",
    },
}

# Static design tokens — type scale, spacing (8px base), radii, shadows, glow.
# Kept separate from THEMES because these don't change between dark/light;
# only colour tokens do.
_STATIC_TOKENS = """    --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --radius:      12px;
    --radius-sm:   8px;
    --radius-pill: 999px;
    --space-1: 4px;  --space-2: 8px;  --space-3: 12px; --space-4: 16px;
    --space-5: 24px; --space-6: 32px; --space-7: 40px; --space-8: 48px;
    --glow-primary: 0 0 24px rgba(108, 92, 231, 0.45);
    --glow-accent:  0 0 24px rgba(0, 212, 255, 0.35);
    --shadow-low:   0 1px 3px rgba(0, 0, 0, 0.3);
    --shadow-med:   0 6px 16px rgba(0, 0, 0, 0.35);
    --shadow-high:  0 16px 40px rgba(0, 0, 0, 0.5);"""

# Component CSS — references only CSS variables, never hardcoded colours.
# This block is injected once; the token values change per theme rerun.
#
# WHY the broad Streamlit selectors below are needed:
# Streamlit renders markdown, headings, captions, labels and widget text via
# its own shadow-DOM-adjacent element tree.  Simply overriding :root colours
# is not enough — Streamlit's own stylesheet hard-codes rgba(49,51,63,…) for
# text in light mode and rgba(250,250,250,…) in dark mode, both with high
# specificity.  We must target the actual containers with !important to win.
# Button/input/uploader selectors are duplicated across both the legacy
# ("baseButton-primary") and current ("stBaseButton-primary") Streamlit
# test-id naming so the theme survives a Streamlit version bump either way.
_COMPONENT_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* { font-family: var(--font-sans) !important; }

/* ── Page & sidebar backgrounds ────────────────────────────────────────── */
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > div:first-child {
    background-color: var(--bg-page) !important;
}
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
    background-color: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-subtle);
}

/* ── Force Streamlit native text to use our text tokens + type scale ────── */
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] span,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] .stMarkdown,
[data-testid="stAppViewContainer"] .stMarkdown p,
[data-testid="stAppViewContainer"] .stMarkdown li,
[data-testid="stAppViewContainer"] [data-testid="stText"] {
    color: var(--text-primary) !important;
    font-size: 14px;             /* Body Regular */
    line-height: 1.55;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] .stMarkdown p {
    color: var(--text-primary) !important;
    font-size: 14px;
}
[data-testid="stAppViewContainer"] h1, [data-testid="stSidebar"] h1 {
    color: var(--text-primary) !important;
    font-size: 32px !important;
    font-weight: 700 !important;
    letter-spacing: -0.01em;
}
[data-testid="stAppViewContainer"] h2, [data-testid="stSidebar"] h2 {
    color: var(--text-primary) !important;
    font-size: 24px !important;
    font-weight: 600 !important;
}
[data-testid="stAppViewContainer"] h3, [data-testid="stSidebar"] h3 {
    color: var(--text-primary) !important;
    font-size: 18px !important;
    font-weight: 600 !important;
}
/* Caption text — Body Small, intentionally muted vs body text */
[data-testid="stCaptionContainer"] p {
    color: var(--text-caption) !important;
    font-size: 12px !important;
}

/* ── Header lockup (gradient mark + wordmark) ─────────────────────────────  */
.app-logo {
    display: flex; align-items: center; gap: var(--space-3);
    margin-bottom: var(--space-1);
}
.app-logo .mark {
    width: 40px; height: 40px; flex-shrink: 0;
    border-radius: var(--radius-sm);
    background: var(--avatar-asst-bg);
    box-shadow: var(--glow-primary);
    display: flex; align-items: center; justify-content: center;
    font-size: 18px;
}
.app-logo .wordmark { font-size: 32px; font-weight: 700; color: var(--text-primary); letter-spacing: -0.01em; }
.sidebar-logo { display: flex; align-items: center; gap: var(--space-2); }
.sidebar-logo .mark {
    width: 28px; height: 28px; flex-shrink: 0;
    border-radius: var(--radius-sm);
    background: var(--avatar-asst-bg);
    display: flex; align-items: center; justify-content: center;
    font-size: 13px;
}
.sidebar-logo .wordmark { font-size: 18px; font-weight: 600; color: var(--text-primary); }

/* ── Buttons ────────────────────────────────────────────────────────────────
   Primary  = solid brand gradient + glow-on-hover, used for the main CTA.
   Secondary= glass surface, used for delete/utility actions.              */
[data-testid="stButton"] button,
[data-testid="baseButton-primary"],
[data-testid="baseButton-secondary"],
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-secondary"] {
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    transition: all 0.15s ease !important;
    border: 1px solid var(--border-subtle) !important;
}
button[kind="primary"],
[data-testid="baseButton-primary"],
[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, var(--primary) 0%, var(--primary-light) 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
}
button[kind="primary"]:hover,
[data-testid="baseButton-primary"]:hover,
[data-testid="stBaseButton-primary"]:hover {
    box-shadow: var(--glow-primary) !important;
    transform: translateY(-1px);
}
button[kind="primary"]:active,
[data-testid="baseButton-primary"]:active,
[data-testid="stBaseButton-primary"]:active {
    transform: translateY(0);
    filter: brightness(0.92);
}
button[kind="secondary"],
[data-testid="baseButton-secondary"],
[data-testid="stBaseButton-secondary"] {
    background: var(--bg-surface-2) !important;
    color: var(--text-primary) !important;
}
button[kind="secondary"]:hover,
[data-testid="baseButton-secondary"]:hover,
[data-testid="stBaseButton-secondary"]:hover {
    border-color: var(--primary-light) !important;
    color: var(--primary-light) !important;
}
button:disabled,
[data-testid="baseButton-primary"]:disabled,
[data-testid="baseButton-secondary"]:disabled {
    opacity: 0.45 !important;
    filter: none !important;
    transform: none !important;
}

/* ── File uploader — glass drop zone with dashed border ──────────────────  */
[data-testid="stFileUploaderDropzone"] {
    background: var(--bg-asst-bubble) !important;
    border: 1.5px dashed var(--border-subtle) !important;
    border-radius: var(--radius) !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--primary-light) !important;
    box-shadow: var(--glow-primary);
}
[data-testid="stFileUploaderDropzone"] button {
    background: linear-gradient(135deg, var(--primary) 0%, var(--primary-light) 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
}

/* ── Chat input — pill input, glow-on-focus, gradient send button ────────  */
[data-testid="stChatInput"] textarea {
    background: var(--bg-surface-2) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius-pill) !important;
    font-size: 16px !important;     /* Body Large */
}
[data-testid="stChatInput"]:has(textarea:focus) {
    box-shadow: var(--glow-primary) !important;
}
[data-testid="stChatInput"] button,
[data-testid="stChatInputSubmitButton"] {
    background: linear-gradient(135deg, var(--primary) 0%, var(--accent) 100%) !important;
    border-radius: var(--radius-pill) !important;
    border: none !important;
}

/* ── Checkboxes — tint with brand primary ─────────────────────────────────  */
[data-testid="stCheckbox"] input[type="checkbox"] { accent-color: var(--primary); }
[data-testid="stCheckbox"] svg { color: var(--primary) !important; }

/* ── Expanders (citations) — glass card ───────────────────────────────────  */
[data-testid="stExpander"] {
    background: var(--bg-asst-bubble) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: var(--radius) !important;
    backdrop-filter: blur(12px);
}

/* ── Alerts (upload result, "searching" banner) ───────────────────────────  */
[data-testid="stAlert"] {
    background: var(--bg-asst-bubble) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: var(--radius) !important;
    backdrop-filter: blur(12px);
}

/* ── Dividers ──────────────────────────────────────────────────────────────  */
[data-testid="stAppViewContainer"] hr, [data-testid="stSidebar"] hr {
    border-color: var(--border-subtle) !important;
    margin: var(--space-4) 0 !important;
}

/* ── Chat bubbles + avatars ────────────────────────────────────────────────  */
.chat-row { display: flex; align-items: flex-start; gap: var(--space-3); margin: var(--space-2) 0; }
.chat-row.user { flex-direction: row-reverse; margin-left: 15%; }
.chat-row.assistant { margin-right: 15%; }
.avatar {
    width: 32px; height: 32px; border-radius: 50%; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center;
    font-size: 14px; color: #FFFFFF;
    box-shadow: var(--shadow-low);
}
.avatar.user { background: var(--avatar-user-bg); }
.avatar.assistant { background: var(--avatar-asst-bg); }
.bubble-col { display: flex; flex-direction: column; gap: var(--space-1); min-width: 0; }
.user-bubble {
    background: var(--bg-user-bubble);
    color: var(--text-user-bubble);
    border-radius: var(--radius) var(--radius) var(--radius-sm) var(--radius);
    padding: 10px 16px;
    font-size: 16px;
    line-height: 1.5;
    box-shadow: var(--shadow-low);
}
.assistant-bubble {
    background: var(--bg-asst-bubble);
    color: var(--text-primary);
    border: 1px solid var(--glass-border);
    backdrop-filter: blur(12px);
    border-radius: var(--radius) var(--radius) var(--radius) var(--radius-sm);
    padding: 10px 16px;
    font-size: 16px;
    line-height: 1.5;
    box-shadow: var(--shadow-low);
}

/* ── Status flags ──────────────────────────────────────────────────────────  */
.flag-thin, .flag-error {
    font-size: 12px;
    font-style: italic;
    margin: 2px 0 2px 44px;   /* aligns under bubble, past the avatar */
}
.flag-thin  { color: var(--flag-thin); }
.flag-error { color: var(--flag-error); }

/* ── Citations ─────────────────────────────────────────────────────────────  */
.citation-label {
    font-family: 'Inter', monospace;
    font-size: 12px;
    color: var(--citation-text);
    margin: 3px 0;
}

/* ── Empty state — soft glow orb behind the prompt ────────────────────────  */
.empty-hint {
    position: relative;
    text-align: center;
    color: var(--empty-hint);
    padding: 80px 0 60px;
    font-size: 16px;
    z-index: 1;
}
.empty-hint::before {
    content: "";
    position: absolute;
    top: 0; left: 50%;
    width: 180px; height: 180px;
    margin-left: -90px;
    background: radial-gradient(circle, var(--primary) 0%, var(--accent) 55%, transparent 75%);
    filter: blur(40px);
    opacity: 0.35;
    z-index: -1;
}

/* ── Sidebar document cards (st.container(key=...), Streamlit ≥1.36) ─────  */
[class*="st-key-doc_card_"] {
    background: var(--bg-asst-bubble) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: var(--radius-sm) !important;
    padding: var(--space-3) !important;
    margin-bottom: var(--space-2) !important;
    position: relative;
    transition: border-color 0.15s ease;
}
[class*="st-key-doc_card_"]:hover { border-color: var(--primary-light) !important; }
.status-dot {
    position: absolute;
    top: var(--space-2); right: var(--space-2);
    width: 8px; height: 8px;
    border-radius: 50%;
}
.status-dot.ready   { background: var(--success); box-shadow: 0 0 6px var(--success); }
.status-dot.failed  { background: var(--danger);  box-shadow: 0 0 6px var(--danger); }
.status-dot.pending { background: var(--warning); box-shadow: 0 0 6px var(--warning); }
.type-chip {
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.02em;
    padding: 1px 7px;
    border-radius: var(--radius-pill);
}
.type-chip.pdf  { background: rgba(255, 82, 82, 0.15); color: var(--danger); border: 1px solid rgba(255, 82, 82, 0.3); }
.type-chip.docx { background: rgba(0, 212, 255, 0.15); color: var(--accent); border: 1px solid rgba(0, 212, 255, 0.3); }

/* ── Clean up Streamlit chrome ─────────────────────────────────────────────  */
#MainMenu { visibility: hidden; }
footer     { visibility: hidden; }
"""


def _inject_theme(theme: str) -> None:
    """
    Inject CSS variables for the chosen theme plus the static component CSS.
    Called on every rerun (Streamlit re-executes the whole script) so the
    theme is always in sync with st.session_state.theme.
    """
    tokens = THEMES[theme]
    root_vars = "\n    ".join(f"{k}: {v};" for k, v in tokens.items())
    full_css = (
        f"<style>\n:root {{\n    {root_vars}\n{_STATIC_TOKENS}\n}}\n"
        f"{_COMPONENT_CSS}\n</style>"
    )
    st.markdown(full_css, unsafe_allow_html=True)


def _card_container(key: str):
    """
    st.container() with a CSS-targetable key when supported.
    Streamlit ≥1.36 assigns a `st-key-<key>` class to the container's
    wrapping div, which is what `[class*="st-key-doc_card_"]` in the CSS
    above targets to render the glass document cards. On older Streamlit
    versions the `key` kwarg doesn't exist — fall back to a plain
    container so the app still runs, just without the card background.
    """
    try:
        return st.container(key=key)
    except TypeError:
        return st.container()


# ── Session state initialisation ──────────────────────────────────────────────

def _init_session() -> None:
    """Initialise all session-state keys exactly once per browser session."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
        logger.info(f"New UI session started: {st.session_state.session_id}")

    if "theme" not in st.session_state:
        st.session_state.theme = "dark"   # default

    if "messages" not in st.session_state:
        # list of {"role": str, "content": str, "citations": list|None,
        #           "is_thin": bool, "is_error": bool, "is_no_context": bool}
        st.session_state.messages = []

    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None   # lazy-init on first query

    if "active_doc_ids" not in st.session_state:
        # set of document_ids the user has toggled ON for chat filtering.
        # Empty set = search ALL documents (no filter).
        st.session_state.active_doc_ids = set()

    if "registry" not in st.session_state:
        init_db()   # idempotent
        st.session_state.registry = DocumentRegistry()

    if "upload_result" not in st.session_state:
        st.session_state.upload_result = None   # {"ok": bool, "msg": str}


def _get_pipeline():
    """
    Return the cached RAGPipeline, creating it on first call.
    Construction triggers Retriever + GroqLLM + ConversationHistory init,
    which loads the cross-encoder model (~500MB). We do this lazily so the
    page renders before the model loads.
    """
    if st.session_state.pipeline is None:
        with st.spinner("Loading models (first query only — ~5s on CPU)…"):
            from backend.llm.pipeline import RAGPipeline
            st.session_state.pipeline = RAGPipeline()
            logger.info("RAGPipeline lazy-initialised for UI session")
    return st.session_state.pipeline


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar() -> None:
    """Theme toggle + upload panel + document list with active-filter toggles."""
    with st.sidebar:

        # ── Header row: title + theme toggle ─────────────────────────────
        hdr_left, hdr_right = st.columns([3, 1])
        hdr_left.markdown(
            f"<div class='sidebar-logo'><div class='mark'>📄</div>"
            f"<div class='wordmark'>{APP_TITLE}</div></div>",
            unsafe_allow_html=True,
        )

        # Theme toggle button — label shows what clicking it WILL switch TO,
        # which is the convention users expect ("Switch to dark mode" when
        # currently in light mode).
        current_theme = st.session_state.theme
        toggle_label  = "☀️" if current_theme == "dark" else "🌙"
        toggle_help   = (
            "Switch to light mode" if current_theme == "dark"
            else "Switch to dark mode"
        )
        if hdr_right.button(toggle_label, help=toggle_help, key="theme_toggle"):
            st.session_state.theme = "light" if current_theme == "dark" else "dark"
            st.rerun()

        st.caption(f"Session: `{st.session_state.session_id[:8]}…`")
        st.divider()

        # ── Upload section ────────────────────────────────────────────────
        st.markdown("### Upload a document")
        uploaded = st.file_uploader(
            label="Choose a PDF or DOCX file",
            type=SUPPORTED_TYPES,
            accept_multiple_files=False,
            help=f"Max {MAX_UPLOAD_MB} MB. Supported: PDF, DOCX.",
            key="file_uploader",
        )

        if uploaded is not None:
            col_btn, col_size = st.columns([2, 1])
            size_kb = len(uploaded.getvalue()) // 1024
            col_size.caption(f"{size_kb} KB")

            if col_btn.button("➕ Add to workspace", use_container_width=True):
                _handle_upload(uploaded)

        # Show last upload result (persists until next upload attempt)
        if st.session_state.upload_result:
            res = st.session_state.upload_result
            if res["ok"]:
                st.success(res["msg"])
            else:
                st.error(res["msg"])

        st.divider()

        # ── Document list ─────────────────────────────────────────────────
        st.markdown("### Your documents")
        _render_document_list()


def _handle_upload(uploaded_file) -> None:
    """
    Read bytes from the Streamlit UploadedFile and call ingest_file().
    No temp file needed — ingest_file() accepts raw bytes directly.
    existing_hashes=set() because DocumentRegistry has no "get all hashes"
    endpoint; full duplicate detection can be added in Section 8.
    """
    from backend.vectorstore.ingest import ingest_file

    file_bytes = uploaded_file.read()
    filename   = uploaded_file.name
    size_mb    = len(file_bytes) / (1024 * 1024)

    if size_mb > MAX_UPLOAD_MB:
        st.session_state.upload_result = {
            "ok":  False,
            "msg": f"File too large ({size_mb:.1f} MB). Limit is {MAX_UPLOAD_MB} MB.",
        }
        return

    with st.spinner(f"Processing {filename}…"):
        try:
            result = ingest_file(
                file_bytes=      file_bytes,
                filename=        filename,
                existing_hashes= set(),
                user_id=         USER_ID,
            )
            chunks = result.get("chunks", "?")
            st.session_state.upload_result = {
                "ok":  True,
                "msg": f"✓ {filename} added ({chunks} chunks indexed).",
            }
            logger.info(f"UI upload succeeded: {filename}, {chunks} chunks")
            # Force a registry refresh so the new doc appears immediately
            st.rerun()
        except Exception as e:
            logger.error(f"UI upload failed for {filename}: {e}")
            st.session_state.upload_result = {
                "ok":  False,
                "msg": f"Upload failed: {e}",
            }


def _render_document_list() -> None:
    """
    List all documents for the current user.
    Each document has:
      - a checkbox to toggle it into/out of the active filter
      - metadata (type, size, pages, date)
      - a delete button (registry-only per Section 6.3 scope)
    """
    registry: DocumentRegistry = st.session_state.registry
    docs = registry.list_documents(USER_ID)

    if not docs:
        st.caption("No documents yet. Upload a PDF or DOCX to get started.")
        return

    active_count = len(st.session_state.active_doc_ids)
    if active_count == 0:
        st.caption(f"{len(docs)} document(s) — searching all")
    else:
        st.caption(f"{len(docs)} document(s) — {active_count} selected for chat")

    for doc in docs:
        _render_doc_row(doc)


def _render_doc_row(doc) -> None:
    """Render one document as a glass card: type chip + status dot + metadata + actions."""
    doc_id   = doc.document_id
    filename = doc.filename
    status   = doc.status       # "ready" | "failed" | "pending"
    pages    = doc.page_count
    size_kb  = doc.file_size_kb
    ftype    = doc.file_type.upper()
    uploaded = doc.uploaded_at

    # Format date concisely
    if isinstance(uploaded, datetime):
        date_str = uploaded.strftime("%d %b %Y")
    else:
        date_str = str(uploaded)[:10]

    chip_class = "pdf" if ftype == "PDF" else "docx"

    with _card_container(f"doc_card_{doc_id}"):
        st.markdown(
            f"<div class='status-dot {status}'></div>"
            f"<span class='type-chip {chip_class}'>{ftype}</span>",
            unsafe_allow_html=True,
        )

        col_check, col_info, col_del = st.columns([0.5, 3.5, 0.5])

        # Active filter checkbox
        is_active = doc_id in st.session_state.active_doc_ids
        toggled = col_check.checkbox(
            label="Select",
            label_visibility="collapsed",
            value=is_active,
            key=f"doc_toggle_{doc_id}",
            help="Include this document in chat",
            disabled=(status != "ready"),
        )
        # Sync checkbox state → active_doc_ids set
        if toggled and doc_id not in st.session_state.active_doc_ids:
            st.session_state.active_doc_ids.add(doc_id)
        elif not toggled and doc_id in st.session_state.active_doc_ids:
            st.session_state.active_doc_ids.discard(doc_id)

        # Document info
        page_str = f"{pages}p · " if pages else ""
        col_info.markdown(
            f"**{filename}**  \n"
            f"<small style='color:var(--text-secondary)'>{page_str}{size_kb} KB · {date_str}</small>",
            unsafe_allow_html=True,
        )

        # Delete button (registry-only)
        if col_del.button("🗑", key=f"del_{doc_id}", help="Remove from workspace"):
            registry: DocumentRegistry = st.session_state.registry
            deleted = registry.delete_document_record(doc_id, USER_ID)
            if deleted:
                st.session_state.active_doc_ids.discard(doc_id)
                logger.info(f"UI: deleted document record {doc_id} ({filename})")
                st.rerun()
            else:
                st.warning(f"Could not delete {filename}.")


# ── Chat area ─────────────────────────────────────────────────────────────────

def render_chat() -> None:
    """Main column: chat history + input box."""
    # Active-filter context banner
    active_ids = st.session_state.active_doc_ids
    if active_ids:
        registry: DocumentRegistry = st.session_state.registry
        docs = registry.list_documents(USER_ID)
        active_names = [d.filename for d in docs if d.document_id in active_ids]
        if active_names:
            names_str = ", ".join(f"**{n}**" for n in active_names[:3])
            suffix = f" + {len(active_names)-3} more" if len(active_names) > 3 else ""
            st.info(f"🔍 Searching: {names_str}{suffix}", icon=None)
    else:
        doc_count = len(st.session_state.registry.list_documents(USER_ID))
        if doc_count > 0:
            st.caption(
                f"Searching across all {doc_count} document(s). "
                "Check documents in the sidebar to focus the search."
            )

    _render_chat_history()

    st.divider()
    _render_input_box()


def _render_chat_history() -> None:
    """Render all messages in session state."""
    messages = st.session_state.messages

    if not messages:
        st.markdown(
            "<div class='empty-hint'>📄 Upload a document, then ask anything about it.</div>",
            unsafe_allow_html=True,
        )
        return

    for msg in messages:
        role      = msg["role"]
        content   = msg["content"]
        citations = msg.get("citations") or []
        is_thin   = msg.get("is_thin", False)
        is_error  = msg.get("is_error", False)
        is_no_ctx = msg.get("is_no_context", False)

        if role == "user":
            st.markdown(
                "<div class='chat-row user'>"
                "<div class='avatar user'>🧑</div>"
                f"<div class='bubble-col'><div class='user-bubble'>{content}</div></div>"
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='chat-row assistant'>"
                "<div class='avatar assistant'>💬</div>"
                f"<div class='bubble-col'><div class='assistant-bubble'>{content}</div></div>"
                "</div>",
                unsafe_allow_html=True,
            )

            if is_thin:
                st.markdown(
                    "<div class='flag-thin'>⚠️ Limited context — answer may be incomplete.</div>",
                    unsafe_allow_html=True,
                )
            if is_error:
                st.markdown(
                    "<div class='flag-error'>⚠️ LLM error — please retry.</div>",
                    unsafe_allow_html=True,
                )

            if citations and not is_no_ctx:
                _render_citations(citations)


def _render_citations(citations: list) -> None:
    """Expandable 'Sources' block under an assistant message."""
    with st.expander(f"📚 Sources ({len(citations)})", expanded=False):
        for c in citations:
            idx      = c.get("index", "?")
            filename = c.get("filename", "unknown")
            page     = c.get("page_number", 0)
            score    = c.get("relevance_score", 0.0)
            label    = c.get("label") or f"[{idx}] {filename}"

            page_str  = f" — Page {page}" if page > 0 else ""
            score_str = f"score: {score:.3f}"

            # colour of the muted score span comes from the theme token
            # via a CSS variable — works because it's inside st.markdown
            # which sits inside the themed page.
            st.markdown(
                f"<div class='citation-label'>{label}{page_str} "
                f"<span style='color:var(--text-muted)'>({score_str})</span></div>",
                unsafe_allow_html=True,
            )


def _render_input_box() -> None:
    """Chat input — st.chat_input pins itself to the bottom of the viewport."""
    query = st.chat_input(
        placeholder="Ask a question about your documents…",
        key="chat_input",
    )
    if query:
        _handle_query(query.strip())


def _handle_query(query: str) -> None:
    """
    Append user message → call RAGPipeline → append assistant message.
    The RAGPipeline internally saves the turn to SQLite (ConversationHistory),
    so we only manage st.session_state.messages for display here.
    """
    if not query:
        return

    # Guard: require at least one ready document
    docs = st.session_state.registry.list_documents(USER_ID)
    ready_docs = [d for d in docs if d.status == "ready"]
    if not ready_docs:
        st.warning("Upload at least one document before asking questions.")
        return

    # Append user message to display history
    st.session_state.messages.append({
        "role":      "user",
        "content":   query,
        "citations": None,
    })

    # Build document_ids filter (None = search all)
    active_ids   = st.session_state.active_doc_ids
    document_ids = list(active_ids) if active_ids else None

    pipeline = _get_pipeline()

    with st.spinner("Thinking…"):
        try:
            response = pipeline.generate_answer(
                query=        query,
                user_id=      USER_ID,
                session_id=   st.session_state.session_id,
                document_ids= document_ids,
            )
        except Exception as e:
            logger.error(f"Unexpected pipeline error: {e}")
            st.session_state.messages.append({
                "role":      "assistant",
                "content":   f"Unexpected error: {e}",
                "citations": [],
                "is_error":  True,
            })
            st.rerun()
            return

    # Citation objects → dicts for JSON-safe session state storage
    citations_dicts = [c.as_dict() for c in response.citations]

    st.session_state.messages.append({
        "role":         "assistant",
        "content":      response.answer,
        "citations":    citations_dicts,
        "is_thin":      response.is_thin_context,
        "is_error":     response.is_error,
        "is_no_context": response.is_no_context,
    })

    st.rerun()


# ── Main layout ───────────────────────────────────────────────────────────────

def main() -> None:
    _init_session()

    # Theme CSS must be injected on every rerun, before any visible element,
    # so that all subsequent st.markdown() calls render with the right tokens.
    _inject_theme(st.session_state.theme)

    render_sidebar()

    st.markdown(
        f"<div class='app-logo'><div class='mark'>💬</div>"
        f"<div class='wordmark'>{APP_TITLE}</div></div>",
        unsafe_allow_html=True,
    )
    st.caption("Chat with your documents — powered by Groq + ChromaDB")

    render_chat()


if __name__ == "__main__" or True:
    main()
