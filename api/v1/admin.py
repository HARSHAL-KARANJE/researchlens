# /api/v1/admin: administrator-only. Admins manage accounts and see system state; they do
# NOT get a route to read or search other users' documents or conversations.

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends

from api.v1.deps import CurrentUser, get_platform, require_admin
from api.v1.schemas import EvaluationIn, JobOut, UserOut, UserPatch
from src.core.errors import Conflict, NotFound
from src.db.repositories import (
    DocumentRepository,
    EvaluationRepository,
    FeedbackRepository,
    JobRepository,
    TokenRepository,
    UserRepository,
)
from src.db.session import session_scope
from src.utils.logger import get_logger

log = get_logger("admin")
router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/users", response_model=list[UserOut])
def users(limit: int = 100, offset: int = 0, _: CurrentUser = Depends(require_admin)):
    with session_scope() as s:
        return [UserOut.model_validate(u) for u in UserRepository(s).list(min(limit, 500), offset)]


@router.patch("/users/{user_id}", response_model=UserOut)
def update_user(user_id: uuid.UUID, body: UserPatch, admin: CurrentUser = Depends(require_admin)):
    with session_scope() as s:
        user = UserRepository(s).get(user_id)
        if user is None:
            raise NotFound("User not found.")
        if user.id == admin.id and (body.role == "user" or body.is_active is False):
            raise Conflict("You cannot remove your own administrator access.")
        if body.role is not None:
            user.role = body.role
        if body.is_active is not None:
            user.is_active = body.is_active
            if not body.is_active:
                TokenRepository(s).revoke_user(user.id)  # log them out everywhere
        # Who changed whom, in the structured log (ids only)
        log.info(
            "admin updated user",
            extra={
                "fields": {"admin": str(admin.id), "user": str(user.id), "role": user.role, "active": user.is_active}
            },
        )
        return UserOut.model_validate(user)


@router.get("/stats")
def stats(_: CurrentUser = Depends(require_admin), platform=Depends(get_platform)):
    with session_scope() as s:
        return {
            "users": UserRepository(s).count(),
            "documents": DocumentRepository(s).counts_by_status(),
            "jobs": JobRepository(s).counts_by_status(),
            "feedback": FeedbackRepository(s).summary(),
            "cache": platform.cache.stats,
            "corpus_cache": {"hits": platform.corpora.hits, "misses": platform.corpora.misses},
            "backends": {
                "vectors": platform.vectors.name,
                "objects": type(platform.objects).__name__,
                "cache": type(platform.cache.backend).__name__,
                "ingest": type(platform.dispatcher).__name__,
            },
        }


@router.get("/jobs", response_model=list[JobOut])
def jobs(limit: int = 50, _: CurrentUser = Depends(require_admin)):
    with session_scope() as s:
        return [JobOut.model_validate(j) for j in JobRepository(s).list_recent(min(limit, 500))]


@router.post("/evaluations", status_code=201)
def add_evaluation(body: EvaluationIn, _: CurrentUser = Depends(require_admin)):
    with session_scope() as s:
        run = EvaluationRepository(s).add(body.name, body.config, body.metrics)
        return {"id": str(run.id)}


@router.get("/evaluations")
def evaluations(_: CurrentUser = Depends(require_admin)):
    with session_scope() as s:
        return [
            {"id": str(r.id), "name": r.name, "config": r.config, "metrics": r.metrics, "created_at": r.created_at}
            for r in EvaluationRepository(s).list()
        ]
