# Testing Guide (Section 8.3)

## Setup — install test dependencies

```powershell
pip install pytest pytest-cov
```

---

## Running tests

### Full test suite
```powershell
pytest
```

### Full suite with coverage report
```powershell
pytest --cov --cov-report=term-missing
```

### Full suite with HTML coverage report
```powershell
pytest --cov --cov-report=html
# Then open htmlcov/index.html in your browser
```

### Fast unit tests only (no Groq API calls, <5s total)
```powershell
pytest -m unit
```

### One section at a time
```powershell
pytest -m ingestion     # Section 2 — parsing, cleaning, chunking
pytest -m vectorstore   # Section 3 — ChromaDB embed + search
pytest -m retrieval     # Section 4 — hybrid search + reranking
pytest -m llm           # Section 5 — RAG pipeline + Groq
pytest -m memory        # Section 6.1 — conversation history
pytest -m multidoc      # Section 6.2 — multi-document filtering
pytest -m workspaces    # Section 6.3 — document registry
```

### Skip slow tests (skips all Groq API calls)
```powershell
pytest -m "not slow"
```

### One specific test file
```powershell
pytest tests/test_ingestion.py
pytest tests/test_retrieval.py -v
```

### One specific test function
```powershell
pytest tests/test_llm.py::test_zero_context_short_circuits
```

---

## Expected run times

| Marker      | Tests | Expected time |
|-------------|-------|---------------|
| unit        | 9     | ~3–5s         |
| vectorstore | 1     | ~5–10s        |
| retrieval   | 5     | ~20–30s       |
| llm         | 4     | ~30–50s       |
| memory      | 5     | ~40–60s       |
| multidoc    | 4     | ~30–50s       |
| workspaces  | 6     | ~20–30s       |
| **Full suite** | **34** | **~3–5 min** |

---

## Coverage notes

- Coverage measures `backend/` only — Streamlit UI (`frontend/`) can't be
  meaningfully tested without a browser session
- `__init__.py` files and the empty `backend/api/` scaffolding are excluded
- Run `pytest --cov --cov-report=html` and open `htmlcov/index.html` to see
  exactly which lines are uncovered
- Current `fail_under = 0` in `pyproject.toml` — raise to 70+ once the
  full suite is reliably green

---

## Performance profiler (not a pytest test)

```powershell
# Synthetic document (5 pages)
python tests/test_performance.py

# Your own PDF
python tests/test_performance.py --file "path\to\your.pdf"

# Custom query
python tests/test_performance.py --file "path\to\your.pdf" --query "Your question here"
```

Results are saved to `data/logs/performance_{timestamp}.json`.
