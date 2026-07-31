"""
tests/test_performance.py  —  RAG System Performance Profiler (Section 8.2)

Measures wall-clock time for each stage of the two critical paths:

  Path 1 — Ingestion:
    validate → parse → clean → chunk → embed → store → register

  Path 2 — Query (retrieval + generation):
    embed query → dense search → BM25 build → BM25 search →
    RRF fusion → cross-encoder rerank → Groq LLM call

Output:
  - Pretty-printed console table (immediate feedback)
  - JSON saved to data/logs/performance_{timestamp}.json (historical record)

Usage:
    # From project root, venv activated:
    python tests/test_performance.py

    # Optional: provide your own PDF for more realistic ingestion numbers:
    python tests/test_performance.py --file path/to/your.pdf

Design notes:
  - Uses a Timer context manager — zero monkey-patching, zero changes to
    backend code. We call backend functions directly and wrap each call.
  - Ingestion stages are timed by calling the internal functions
    (process_document stages, get_embedder().embed_texts, store.add_chunks)
    directly, not just wrapping ingest_file() as a black box.
  - Query stages are timed by calling Retriever internals directly,
    mirroring exactly what Retriever.retrieve() does internally (verified
    against retriever.py source).
  - A small synthetic PDF is generated if no --file arg is provided, using
    reportlab (already a test dependency from test_workspaces.py).
  - Results are printed even if some stages fail, so partial timing data
    is never lost.
  - USER_ID is "perf_test_user" — isolated from "default_user" so profiling
    runs don't pollute the main workspace's document list.
  - After profiling, the test document is cleaned up from ChromaDB and
    SQLite so repeated runs don't accumulate stale data.
"""

from __future__ import annotations

import sys
import json
import time
import argparse
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

# ── Path setup ────────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ── Constants ─────────────────────────────────────────────────────────────────
PERF_USER_ID   = "perf_test_user"
TEST_QUERY     = "What are the main topics covered in this document?"
OUTPUT_DIR     = _PROJECT_ROOT / "data" / "logs"
COLUMN_WIDTH   = 38   # label column width for console table

# ── Timer ─────────────────────────────────────────────────────────────────────

@dataclass
class TimingResult:
    label: str
    elapsed_s: float
    note: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error

    def as_dict(self) -> dict:
        return {
            "label":     self.label,
            "elapsed_s": round(self.elapsed_s, 4),
            "note":      self.note,
            "error":     self.error,
        }


class Profiler:
    """Collects TimingResult entries and renders them as a table + JSON."""

    def __init__(self, name: str):
        self.name = name
        self.results: list[TimingResult] = []
        self._section_start: float = time.perf_counter()

    @contextmanager
    def measure(self, label: str, note: str = ""):
        """Context manager — times the block and appends a TimingResult."""
        start = time.perf_counter()
        error = ""
        try:
            yield
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            raise
        finally:
            elapsed = time.perf_counter() - start
            self.results.append(TimingResult(
                label=label,
                elapsed_s=elapsed,
                note=note,
                error=error,
            ))

    def total_s(self) -> float:
        return sum(r.elapsed_s for r in self.results if r.ok)

    def print_table(self) -> None:
        sep   = "─" * (COLUMN_WIDTH + 22)
        print(f"\n{'═' * (COLUMN_WIDTH + 22)}")
        print(f"  {self.name}")
        print(f"{'═' * (COLUMN_WIDTH + 22)}")
        print(f"  {'Stage':<{COLUMN_WIDTH}} {'Time':>8}   {'Note'}")
        print(sep)
        for r in self.results:
            status = "✓" if r.ok else "✗"
            time_str = f"{r.elapsed_s:.3f}s"
            note_str = r.error if r.error else r.note
            print(f"  {status} {r.label:<{COLUMN_WIDTH-2}} {time_str:>8}   {note_str}")
        print(sep)
        print(f"  {'TOTAL':<{COLUMN_WIDTH}} {self.total_s():>8.3f}s")
        print(f"{'═' * (COLUMN_WIDTH + 22)}\n")

    def as_dict(self) -> dict:
        return {
            "section":    self.name,
            "total_s":    round(self.total_s(), 4),
            "stages":     [r.as_dict() for r in self.results],
        }


# ── Synthetic test document ────────────────────────────────────────────────────

def _make_test_pdf(num_pages: int = 5) -> bytes:
    """
    Generate a small synthetic PDF using reportlab.
    Returns PDF bytes. Used when no --file argument is provided.
    reportlab is a test dependency (already used in test_workspaces.py).
    """
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        import io

        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=A4)
        width, height = A4

        for page in range(1, num_pages + 1):
            c.setFont("Helvetica-Bold", 16)
            c.drawString(72, height - 80, f"Performance Test Document — Page {page}")
            c.setFont("Helvetica", 11)
            y = height - 120
            for para in range(6):
                text = (
                    f"This is paragraph {para + 1} on page {page}. "
                    "It contains sample text used to benchmark the RAG ingestion "
                    "pipeline including parsing, cleaning, chunking, and embedding. "
                    "The quick brown fox jumps over the lazy dog. "
                    "Artificial intelligence and machine learning are transforming "
                    "information retrieval systems by enabling semantic search "
                    "capabilities beyond simple keyword matching. "
                    "Vector databases store high-dimensional embeddings that capture "
                    "the semantic meaning of text passages for similarity search."
                )
                # Wrap text manually at ~90 chars
                words = text.split()
                line, lines = [], []
                for word in words:
                    if len(" ".join(line + [word])) > 90:
                        lines.append(" ".join(line))
                        line = [word]
                    else:
                        line.append(word)
                if line:
                    lines.append(" ".join(line))
                for ln in lines:
                    if y < 80:
                        break
                    c.drawString(72, y, ln)
                    y -= 16
                y -= 8
            c.showPage()

        c.save()
        return buf.getvalue()

    except ImportError:
        raise RuntimeError(
            "reportlab is required for synthetic test PDF generation.\n"
            "Install it with: pip install reportlab"
        )


# ── Ingestion profiler ─────────────────────────────────────────────────────────

def profile_ingestion(file_bytes: bytes, filename: str) -> tuple[Profiler, Optional[str]]:
    """
    Time each stage of the ingestion pipeline individually.
    Returns (profiler, document_id) — document_id is None if ingestion failed.
    """
    from backend.memory.db import init_db
    from backend.ingestion.pipeline import (
        validate_file, get_file_hash, get_file_type,
        process_document,
    )
    from backend.ingestion.parsers.registry import get_parser
    from backend.ingestion.cleaner import clean_text
    from backend.ingestion.chunker import chunk_document
    from backend.embeddings.sentence_transformer import get_embedder
    from backend.vectorstore.chroma import get_vector_store
    from backend.memory.documents import DocumentRegistry

    init_db()
    p = Profiler("PATH 1 — INGESTION")
    document_id = None

    # We run stages individually rather than calling ingest_file() so we
    # get per-stage timing. This mirrors ingest_file()'s logic exactly.

    # Stage 1 — Validate + hash
    try:
        with p.measure("validate + hash", f"{len(file_bytes)//1024} KB"):
            validate_file(file_bytes, filename)
            file_hash = get_file_hash(file_bytes)
            file_type = get_file_type(filename)
    except Exception:
        p.print_table()
        return p, None

    # Stage 2 — Parse
    parsed = None
    try:
        with p.measure("parse", filename):
            parser = get_parser(filename)
            parsed = parser.parse(file_bytes, filename)
    except Exception:
        p.print_table()
        return p, None

    # Stage 3 — Clean
    cleaned_text = None
    try:
        with p.measure("clean text",
                       f"{len(parsed.text):,} chars → "):
            cleaned_text = clean_text(parsed.text)
        # Update note with output size now we have it
        p.results[-1].note = (
            f"{len(parsed.text):,} → {len(cleaned_text):,} chars"
        )
    except Exception:
        p.print_table()
        return p, None

    # Stage 4 — Chunk
    chunks = None
    try:
        import uuid
        from datetime import datetime as dt
        document_id = str(uuid.uuid4())
        with p.measure("chunk"):
            chunks = chunk_document(
                text=        cleaned_text,
                document_id= document_id,
                filename=    filename,
                file_type=   file_type,
                uploaded_at= dt.utcnow(),
                page_count=  parsed.page_count,
            )
        p.results[-1].note = f"{len(chunks)} chunks produced"
    except Exception:
        p.print_table()
        return p, None

    # Stage 5 — Embed
    embeddings = None
    try:
        embedder = get_embedder()
        texts = [c.text for c in chunks]
        with p.measure("embed chunks", f"{len(texts)} chunks"):
            embeddings = embedder.embed_texts(texts)
        # throughput note
        elapsed = p.results[-1].elapsed_s
        throughput = len(texts) / elapsed if elapsed > 0 else 0
        p.results[-1].note = f"{len(texts)} chunks @ {throughput:.1f} chunks/s"
    except Exception:
        p.print_table()
        return p, None

    # Stage 6 — Store in ChromaDB
    try:
        store = get_vector_store()
        for chunk in chunks:
            chunk.metadata.__dict__["user_id"] = PERF_USER_ID
        with p.measure("store in ChromaDB", f"{len(chunks)} chunks"):
            store.add_chunks(chunks, embeddings)
    except Exception:
        p.print_table()
        return p, None

    # Stage 7 — Register in SQLite
    try:
        registry = DocumentRegistry()
        with p.measure("register in SQLite"):
            registry.register_document(
                document_id=  document_id,
                user_id=      PERF_USER_ID,
                filename=     filename,
                file_type=    file_type.value,
                file_size_kb= int(len(file_bytes) / 1024),
                page_count=   parsed.page_count,
                status=       "ready",
            )
    except Exception:
        pass   # Registry failure is non-blocking per Section 6.3 design

    p.print_table()
    return p, document_id


# ── Query profiler ─────────────────────────────────────────────────────────────

def profile_query(document_id: str, query: str) -> Profiler:
    """
    Time each stage of the retrieval + generation pipeline.
    Mirrors Retriever.retrieve() internals exactly (verified against source).
    """
    from backend.core.config import settings
    from backend.embeddings.sentence_transformer import get_embedder
    from backend.vectorstore.chroma import get_vector_store
    from backend.retrieval.bm25_index import BM25Index
    from backend.retrieval.fusion import reciprocal_rank_fusion
    from backend.retrieval.reranker import Reranker
    from backend.retrieval.citations import extract_citations
    from backend.retrieval.retriever import _build_where_filter, _chroma_results_to_dicts
    from backend.llm.groq_llm import GroqLLM
    from backend.llm.prompt_builder import SYSTEM_PROMPT, build_user_prompt

    p = Profiler("PATH 2 — QUERY (retrieval + generation)")

    k         = settings.RETRIEVAL_TOP_K
    n         = settings.RETRIEVAL_RERANK_TOP_N
    embedder  = get_embedder()
    store     = get_vector_store()
    reranker  = Reranker()
    llm       = GroqLLM()
    document_ids = [document_id]
    where_filter = _build_where_filter(PERF_USER_ID, document_ids)

    # Stage 1 — Embed query
    query_embedding = None
    try:
        with p.measure("embed query"):
            query_embedding = embedder.embed_query(query)
        p.results[-1].note = "384-dim MiniLM vector"
    except Exception:
        p.print_table()
        return p

    # Stage 2 — Dense search (ChromaDB)
    dense_results = []
    try:
        with p.measure("dense search (ChromaDB)", f"top_k={k}"):
            chroma_result = store._collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
            dense_results = _chroma_results_to_dicts(
                ids=        chroma_result["ids"][0],
                documents=  chroma_result["documents"][0],
                metadatas=  chroma_result["metadatas"][0],
                distances=  chroma_result["distances"][0],
            )
        p.results[-1].note = f"{len(dense_results)} results"
    except Exception:
        pass   # continue to BM25 even if dense fails

    # Stage 3 — BM25 index build
    bm25 = None
    try:
        with p.measure("BM25 index build"):
            bm25 = BM25Index(
                vectorstore=  store,
                user_id=      PERF_USER_ID,
                document_ids= document_ids,
            )
            bm25.build()
        chunk_count = len(bm25._corpus) if hasattr(bm25, "_corpus") else "?"
        p.results[-1].note = f"{chunk_count} chunks indexed"
    except Exception:
        pass

    # Stage 4 — BM25 search
    bm25_results = []
    try:
        with p.measure("BM25 search", f"top_k={k}"):
            bm25_results = bm25.search(query=query, top_k=k) if bm25 else []
        p.results[-1].note = f"{len(bm25_results)} results"
    except Exception:
        pass

    # Stage 5 — RRF fusion
    fused = []
    try:
        with p.measure("RRF fusion"):
            fused = reciprocal_rank_fusion(
                dense_results= dense_results,
                bm25_results=  bm25_results,
                top_k=         k,
            )
        p.results[-1].note = f"{len(fused)} unique chunks"
    except Exception:
        pass

    # Stage 6 — Cross-encoder rerank (the expensive step on CPU)
    reranked = []
    try:
        with p.measure("cross-encoder rerank", f"top_n={n}"):
            reranked = reranker.rerank(query=query, chunks=fused, top_n=n)
        elapsed  = p.results[-1].elapsed_s
        per_pair = (elapsed / len(fused) * 1000) if fused else 0
        p.results[-1].note = (
            f"{len(fused)} → {len(reranked)} chunks "
            f"({per_pair:.1f}ms/pair)"
        )
    except Exception:
        pass

    # Stage 7 — Citation extraction
    citations = []
    try:
        with p.measure("citation extraction"):
            citations = extract_citations(reranked)
        p.results[-1].note = f"{len(citations)} citations"
    except Exception:
        pass

    # Stage 8 — Groq LLM call
    try:
        user_prompt = build_user_prompt(
            query=     query,
            chunks=    reranked,
            citations= citations,
            history=   [],
        )
        with p.measure("Groq LLM call"):
            raw_answer = llm.generate(
                system_prompt= SYSTEM_PROMPT,
                user_prompt=   user_prompt,
                temperature=   settings.LLM_TEMPERATURE,
                max_tokens=    settings.LLM_MAX_TOKENS,
            )
        answer_words = len(raw_answer.split())
        p.results[-1].note = f"~{answer_words} words in response"
    except Exception as e:
        p.results.append(TimingResult(
            label=     "Groq LLM call",
            elapsed_s= 0.0,
            error=     str(e),
        ))

    p.print_table()
    return p


# ── Cleanup ────────────────────────────────────────────────────────────────────

def cleanup(document_id: Optional[str]) -> None:
    """Remove the test document from ChromaDB and SQLite after profiling."""
    if not document_id:
        return
    try:
        from backend.vectorstore.chroma import get_vector_store
        from backend.memory.documents import DocumentRegistry

        store = get_vector_store()
        # ChromaDB: delete all chunks where document_id matches
        store._collection.delete(
            where={"document_id": {"$eq": document_id}}
        )

        registry = DocumentRegistry()
        registry.delete_document_record(document_id, PERF_USER_ID)

        print(f"  ✓ Cleanup complete (document_id={document_id[:8]}…)\n")
    except Exception as e:
        print(f"  ⚠ Cleanup warning: {e}\n")


# ── JSON output ────────────────────────────────────────────────────────────────

def save_json(
    ingest_profiler: Profiler,
    query_profiler:  Profiler,
    meta: dict,
) -> Path:
    """Save profiling results to data/logs/performance_{timestamp}.json"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path  = OUTPUT_DIR / f"performance_{timestamp}.json"

    payload = {
        "timestamp":  datetime.now().isoformat(),
        "metadata":   meta,
        "ingestion":  ingest_profiler.as_dict(),
        "query":      query_profiler.as_dict(),
        "summary": {
            "ingestion_total_s": round(ingest_profiler.total_s(), 4),
            "query_total_s":     round(query_profiler.total_s(), 4),
            "bottleneck_ingestion": max(
                (r for r in ingest_profiler.results if r.ok),
                key=lambda r: r.elapsed_s,
                default=None,
            ).label if any(r.ok for r in ingest_profiler.results) else "N/A",
            "bottleneck_query": max(
                (r for r in query_profiler.results if r.ok),
                key=lambda r: r.elapsed_s,
                default=None,
            ).label if any(r.ok for r in query_profiler.results) else "N/A",
        },
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"  📄 Results saved → {out_path}\n")
    return out_path


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG System Performance Profiler"
    )
    parser.add_argument(
        "--file", "-f",
        type=str,
        default=None,
        help="Path to a PDF or DOCX file to use for ingestion profiling. "
             "If not provided, a synthetic 5-page PDF is generated.",
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        default=TEST_QUERY,
        help=f"Query to use for retrieval profiling. "
             f"Default: '{TEST_QUERY}'",
    )
    parser.add_argument(
        "--pages", "-p",
        type=int,
        default=5,
        help="Number of pages in the synthetic PDF (ignored if --file provided). "
             "Default: 5",
    )
    args = parser.parse_args()

    print("\n" + "═" * 60)
    print("  RAG SYSTEM — PERFORMANCE PROFILER")
    print("  Section 8.2")
    print("═" * 60)

    # ── Prepare test document ─────────────────────────────────────────────
    if args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"\n  ✗ File not found: {args.file}")
            sys.exit(1)
        file_bytes = file_path.read_bytes()
        filename   = file_path.name
        print(f"\n  Using provided file: {filename} ({len(file_bytes)//1024} KB)")
    else:
        print(f"\n  No file provided — generating synthetic {args.pages}-page PDF…")
        try:
            file_bytes = _make_test_pdf(num_pages=args.pages)
            filename   = f"perf_test_{args.pages}pages.pdf"
            print(f"  Generated: {filename} ({len(file_bytes)//1024} KB)")
        except RuntimeError as e:
            print(f"\n  ✗ {e}")
            sys.exit(1)

    meta = {
        "filename":   filename,
        "file_size_kb": len(file_bytes) // 1024,
        "query":      args.query,
        "user_id":    PERF_USER_ID,
    }

    # ── Path 1: Ingestion ─────────────────────────────────────────────────
    print("\n  Running ingestion profiling…")
    ingest_p, document_id = profile_ingestion(file_bytes, filename)

    if not document_id:
        print("\n  ✗ Ingestion failed — cannot profile query path.")
        print("    Check the error above and verify your backend is configured.\n")
        sys.exit(1)

    # ── Path 2: Query ─────────────────────────────────────────────────────
    print(f"  Running query profiling (query: '{args.query[:50]}…')")
    query_p = profile_query(document_id, args.query)

    # ── Summary ───────────────────────────────────────────────────────────
    print("═" * 60)
    print("  SUMMARY")
    print("═" * 60)
    print(f"  Ingestion total : {ingest_p.total_s():.3f}s")
    print(f"  Query total     : {query_p.total_s():.3f}s")

    # Identify bottlenecks
    ok_ingest = [r for r in ingest_p.results if r.ok]
    ok_query  = [r for r in query_p.results  if r.ok]
    if ok_ingest:
        bn_i = max(ok_ingest, key=lambda r: r.elapsed_s)
        print(f"  Ingestion bottleneck: {bn_i.label} ({bn_i.elapsed_s:.3f}s)")
    if ok_query:
        bn_q = max(ok_query, key=lambda r: r.elapsed_s)
        print(f"  Query bottleneck    : {bn_q.label} ({bn_q.elapsed_s:.3f}s)")
    print("═" * 60)

    # ── Save JSON ─────────────────────────────────────────────────────────
    save_json(ingest_p, query_p, meta)

    # ── Cleanup ───────────────────────────────────────────────────────────
    print("  Cleaning up test data…")
    cleanup(document_id)


if __name__ == "__main__":
    main()
