"""
backend/memory/resumes.py — ResumeRegistry

Same pattern as DocumentRegistry (backend/memory/documents.py) and
ChatSessionRegistry (backend/memory/sessions.py): each method opens its
own short-lived SQLAlchemy session via get_session() and closes it in a
finally block.
"""

from __future__ import annotations
from typing import List, Optional

from backend.core.logging import logger
from backend.memory.db import get_session
from backend.memory.models import ResumeProfile


class ResumeRegistry:

    def save_resume(
        self,
        resume_id: str,
        user_id: str,
        filename: str,
        fields: dict,
        raw_text: str,
        embedding: List[float],
    ) -> ResumeProfile:
        db = get_session()
        try:
            record = ResumeProfile(
                resume_id=resume_id,
                user_id=user_id,
                filename=filename,
                name=fields.get("name", ""),
                email=fields.get("email", ""),
                phone=fields.get("phone", ""),
                location=fields.get("location", ""),
                linkedin=fields.get("linkedin", ""),
                education=fields.get("education", []),
                experience=fields.get("experience", []),
                skills=fields.get("skills", []),
                raw_text=raw_text,
                embedding=embedding,
                status="ready",
            )
            db.add(record)
            db.commit()
            db.refresh(record)
            logger.info(f"Saved resume profile: {resume_id} ({fields.get('name') or filename})")
            return record
        finally:
            db.close()

    def list_resumes(self, user_id: str) -> List[ResumeProfile]:
        db = get_session()
        try:
            return (
                db.query(ResumeProfile)
                .filter(ResumeProfile.user_id == user_id)
                .order_by(ResumeProfile.uploaded_at.desc())
                .all()
            )
        finally:
            db.close()

    def get_resume(self, resume_id: str, user_id: str) -> Optional[ResumeProfile]:
        db = get_session()
        try:
            return (
                db.query(ResumeProfile)
                .filter(ResumeProfile.resume_id == resume_id, ResumeProfile.user_id == user_id)
                .first()
            )
        finally:
            db.close()

    def delete_resume(self, resume_id: str, user_id: str) -> bool:
        db = get_session()
        try:
            count = (
                db.query(ResumeProfile)
                .filter(ResumeProfile.resume_id == resume_id, ResumeProfile.user_id == user_id)
                .delete()
            )
            db.commit()
            return count > 0
        finally:
            db.close()
