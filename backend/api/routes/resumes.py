"""
backend/api/routes/resumes.py — Resume upload, profile listing, and JD matching

POST   /api/resumes/upload   -> parse resume, extract fields, store profile
GET    /api/resumes          -> list all resume profiles (for the side panel)
GET    /api/resumes/{id}     -> single profile detail
DELETE /api/resumes/{id}     -> remove a resume
POST   /api/resumes/match    -> {job_description} -> ranked candidate list

Reuses the existing document parsing pipeline (same PDF/DOCX parsers
already used for regular documents) rather than duplicating file-reading
logic — resumes go through the identical parse step, just with a
different downstream path (field extraction + embedding instead of
chunking + chat indexing).
"""

from __future__ import annotations
import uuid
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel
from fastapi import APIRouter, UploadFile, File, HTTPException

from backend.core.logging import logger
from backend.memory.db import init_db
from backend.memory.resumes import ResumeRegistry
from backend.embeddings.sentence_transformer import get_embedder
from backend.resume.extractor import extract_resume_fields
from backend.resume.matcher import match_resumes

# Reuses the same parser registry the main document pipeline uses —
# see backend/ingestion/parsers/registry.py in the existing codebase.
from backend.ingestion.parsers.registry import get_parser

router = APIRouter(tags=["resumes"])

USER_ID = "default_user"


def _get_registry() -> ResumeRegistry:
    init_db()
    return ResumeRegistry()


# ── Response models ───────────────────────────────────────────────────────────

class ResumeProfileResponse(BaseModel):
    resume_id:  str
    filename:   str
    name:       str
    email:      str
    phone:      str
    location:   str
    linkedin:   str
    education:  List[dict]
    experience: List[dict]
    skills:     List[str]
    status:     str
    uploaded_at: str

class UploadResumeResponse(BaseModel):
    resume_id: str
    filename:  str
    profile:   ResumeProfileResponse
    message:   str

class DeleteResumeResponse(BaseModel):
    deleted:   bool
    resume_id: str

class MatchRequest(BaseModel):
    job_description: str
    top_n: Optional[int] = 5

class MatchResult(BaseModel):
    resume_id: str
    name:      str
    filename:  str
    email:     str
    location:  str
    skills:    List[str]
    score:     int
    reason:    str

class MatchResponse(BaseModel):
    results: List[MatchResult]
    total_resumes_considered: int

# ── Helpers ───────────────────────────────────────────────────────────────────

def _record_to_response(r) -> ResumeProfileResponse:
    return ResumeProfileResponse(
        resume_id=r.resume_id,
        filename=r.filename,
        name=r.name or "",
        email=r.email or "",
        phone=r.phone or "",
        location=r.location or "",
        linkedin=r.linkedin or "",
        education=r.education or [],
        experience=r.experience or [],
        skills=r.skills or [],
        status=r.status,
        uploaded_at=r.uploaded_at.isoformat(),
    )

# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("/resumes/upload", response_model=UploadResumeResponse)
async def upload_resume(file: UploadFile = File(...)):
    filename  = file.filename or "resume"
    extension = Path(filename).suffix.lower().lstrip(".")
    if extension not in ("pdf", "docx"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '.{extension}'. Only PDF and DOCX are supported.",
        )

    file_bytes = await file.read()

    try:
        # get_parser() looks up by filename (it derives the extension
        # internally), not by a bare extension string — matches
        # backend/ingestion/parsers/registry.py exactly.
        parser = get_parser(filename)
        parsed = parser.parse(file_bytes, filename)
        raw_text = parsed.text
    except ValueError as e:
        # BaseParser's contract (base.py): parse() raises ValueError with
        # a user-friendly message on failure — pass that straight through.
        logger.error(f"Resume parsing failed for {filename}: {e}")
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error parsing resume {filename}: {e}")
        raise HTTPException(status_code=422, detail=f"Could not parse resume: {e}")

    if not raw_text or len(raw_text.strip()) < 50:
        raise HTTPException(
            status_code=422,
            detail="Couldn't extract meaningful text from this file — it may be a scanned "
                   "image PDF without selectable text, or empty.",
        )

    fields = extract_resume_fields(raw_text)

    embedder = get_embedder()
    embedding = embedder.embed_texts([raw_text])[0]
    # numpy floats aren't JSON-serialisable as-is — cast explicitly
    embedding = [float(x) for x in embedding]

    resume_id = str(uuid.uuid4())
    registry = _get_registry()
    record = registry.save_resume(
        resume_id=resume_id,
        user_id=USER_ID,
        filename=filename,
        fields=fields,
        raw_text=raw_text,
        embedding=embedding,
    )

    return UploadResumeResponse(
        resume_id=resume_id,
        filename=filename,
        profile=_record_to_response(record),
        message=f"Parsed and indexed {fields.get('name') or filename}.",
    )


@router.get("/resumes", response_model=List[ResumeProfileResponse])
async def list_resumes():
    registry = _get_registry()
    records = registry.list_resumes(USER_ID)
    return [_record_to_response(r) for r in records]


@router.get("/resumes/{resume_id}", response_model=ResumeProfileResponse)
async def get_resume(resume_id: str):
    registry = _get_registry()
    record = registry.get_resume(resume_id, USER_ID)
    if not record:
        raise HTTPException(status_code=404, detail=f"Resume '{resume_id}' not found.")
    return _record_to_response(record)


@router.delete("/resumes/{resume_id}", response_model=DeleteResumeResponse)
async def delete_resume(resume_id: str):
    registry = _get_registry()
    deleted = registry.delete_resume(resume_id, USER_ID)
    return DeleteResumeResponse(deleted=deleted, resume_id=resume_id)


@router.post("/resumes/match", response_model=MatchResponse)
async def match_candidates(request: MatchRequest):
    jd = request.job_description.strip()
    if not jd:
        raise HTTPException(status_code=400, detail="Job description cannot be empty.")

    registry = _get_registry()
    total = len(registry.list_resumes(USER_ID))

    results = match_resumes(job_description=jd, user_id=USER_ID, top_n=request.top_n or 5)

    return MatchResponse(
        results=[MatchResult(**r) for r in results],
        total_resumes_considered=total,
    )
