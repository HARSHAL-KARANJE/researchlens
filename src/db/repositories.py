# Repositories: the only place that writes SQL queries for the API and the workers.
#
# Rule: every method that reads or changes user data takes the owner's id and filters by
# it in the query itself. A wrong id gives NotFound, the same as an id that does not
# exist, so one user cannot even learn that another user's document exists.

from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone

from typing import cast

from sqlalchemy import delete, func, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.orm import Session

from src.core.errors import Conflict, NotFound
from src.db.models import (
    Conversation,
    Document,
    EvaluationRun,
    Feedback,
    Message,
    OAuthAccount,
    ProcessingJob,
    RefreshToken,
    ResearchProject,
    User,
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: datetime | None) -> datetime | None:
    # SQLite gives naive datetimes back; treat them as UTC
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


class UserRepository:
    def __init__(self, session: Session):
        self.s = session

    def by_email(self, email: str) -> User | None:
        return self.s.scalar(select(User).where(User.email == email.strip().lower()))

    def get(self, user_id: uuid.UUID) -> User | None:
        return self.s.get(User, user_id)

    def create(
        self, email: str, password_hash: str | None, role: str = "user", display_name: str | None = None
    ) -> User:
        email = email.strip().lower()
        if self.by_email(email):
            raise Conflict("An account with this email already exists.")
        user = User(email=email, password_hash=password_hash, role=role, display_name=display_name)
        self.s.add(user)
        self.s.flush()
        return user

    def count(self) -> int:
        return self.s.scalar(select(func.count()).select_from(User)) or 0

    def list(self, limit: int = 100, offset: int = 0) -> Sequence[User]:
        return self.s.scalars(select(User).order_by(User.created_at).limit(limit).offset(offset)).all()

    def by_oauth(self, provider: str, subject: str) -> User | None:
        link = self.s.scalar(
            select(OAuthAccount).where(OAuthAccount.provider == provider, OAuthAccount.subject == subject)
        )
        return self.s.get(User, link.user_id) if link else None

    def link_oauth(self, user: User, provider: str, subject: str, email: str | None) -> None:
        self.s.add(OAuthAccount(user_id=user.id, provider=provider, subject=subject, email=email))
        self.s.flush()


class TokenRepository:
    def __init__(self, session: Session):
        self.s = session

    def add(self, token: RefreshToken) -> None:
        self.s.add(token)
        self.s.flush()

    def by_hash(self, token_hash: str) -> RefreshToken | None:
        return self.s.scalar(select(RefreshToken).where(RefreshToken.token_hash == token_hash))

    def revoke(self, token: RefreshToken) -> None:
        token.revoked_at = utcnow()

    def revoke_family(self, family_id: uuid.UUID) -> int:
        result = cast(
            CursorResult,
            self.s.execute(
                update(RefreshToken)
                .where(RefreshToken.family_id == family_id, RefreshToken.revoked_at.is_(None))
                .values(revoked_at=utcnow())
            ),
        )
        return result.rowcount or 0

    def revoke_user(self, user_id: uuid.UUID) -> int:
        result = cast(
            CursorResult,
            self.s.execute(
                update(RefreshToken)
                .where(RefreshToken.user_id == user_id, RefreshToken.revoked_at.is_(None))
                .values(revoked_at=utcnow())
            ),
        )
        return result.rowcount or 0

    @staticmethod
    def is_usable(token: RefreshToken) -> bool:
        expires = _aware(token.expires_at)
        return token.revoked_at is None and expires is not None and expires > utcnow()


class DocumentRepository:
    def __init__(self, session: Session):
        self.s = session

    def get_owned(self, document_id: uuid.UUID, owner_id: uuid.UUID) -> Document:
        doc = self.s.scalar(select(Document).where(Document.id == document_id, Document.owner_id == owner_id))
        if doc is None:
            raise NotFound("Document not found.")
        return doc

    def get_any(self, document_id: uuid.UUID) -> Document | None:
        # Workers and admins only: no ownership filter
        return self.s.get(Document, document_id)

    def list_owned(self, owner_id: uuid.UUID, status: str | None = None) -> Sequence[Document]:
        query = select(Document).where(Document.owner_id == owner_id)
        if status:
            query = query.where(Document.status == status)
        return self.s.scalars(query.order_by(Document.created_at.desc())).all()

    def owned_ready(self, owner_id: uuid.UUID, document_ids: Iterable[uuid.UUID] | None) -> list[Document]:
        """The documents a question may search: owned by this user and ready. With ids given,
        every id must be owned and ready, else NotFound / Conflict (never a silent subset)."""
        query = select(Document).where(Document.owner_id == owner_id)
        if document_ids is not None:
            wanted = set(document_ids)
            if not wanted:
                return []
            docs = list(self.s.scalars(query.where(Document.id.in_(wanted))).all())
            missing = wanted - {d.id for d in docs}
            if missing:
                raise NotFound("Document not found.", ids=sorted(str(i) for i in missing))
            not_ready = [d.filename for d in docs if d.status != "ready"]
            if not_ready:
                raise Conflict("Some selected documents are not ready yet.", documents=not_ready)
            return sorted(docs, key=lambda d: d.created_at)
        return list(self.s.scalars(query.where(Document.status == "ready").order_by(Document.created_at)).all())

    def by_hash(self, owner_id: uuid.UUID, sha256: str) -> Document | None:
        return self.s.scalar(select(Document).where(Document.owner_id == owner_id, Document.sha256 == sha256))

    def name_taken(self, owner_id: uuid.UUID, filename: str) -> bool:
        count = self.s.scalar(
            select(func.count())
            .select_from(Document)
            .where(Document.owner_id == owner_id, Document.filename == filename)
        )
        return (count or 0) > 0

    def unique_name(self, owner_id: uuid.UUID, filename: str) -> str:
        # "paper.pdf" -> "paper (2).pdf" when the name is used by a different file
        if not self.name_taken(owner_id, filename):
            return filename
        stem, dot, ext = filename.rpartition(".")
        stem = stem if dot else filename
        for n in range(2, 1000):
            candidate = f"{stem} ({n}).{ext}" if dot else f"{stem} ({n})"
            if not self.name_taken(owner_id, candidate):
                return candidate
        raise Conflict("Too many documents with this name.")

    def add(self, doc: Document) -> Document:
        self.s.add(doc)
        self.s.flush()
        return doc

    def delete(self, doc: Document) -> None:
        self.s.delete(doc)
        self.s.flush()

    def counts_by_status(self) -> dict[str, int]:
        rows = self.s.execute(select(Document.status, func.count()).group_by(Document.status)).all()
        return {status: n for status, n in rows}


class JobRepository:
    def __init__(self, session: Session):
        self.s = session

    def create(self, document: Document, kind: str = "ingest") -> ProcessingJob:
        job = ProcessingJob(document_id=document.id, owner_id=document.owner_id, kind=kind)
        self.s.add(job)
        self.s.flush()
        return job

    def get(self, job_id: uuid.UUID) -> ProcessingJob | None:
        return self.s.get(ProcessingJob, job_id)

    def get_owned(self, job_id: uuid.UUID, owner_id: uuid.UUID) -> ProcessingJob:
        job = self.s.scalar(select(ProcessingJob).where(ProcessingJob.id == job_id, ProcessingJob.owner_id == owner_id))
        if job is None:
            raise NotFound("Job not found.")
        return job

    def latest_for(self, document_id: uuid.UUID) -> ProcessingJob | None:
        return self.s.scalar(
            select(ProcessingJob)
            .where(ProcessingJob.document_id == document_id)
            .order_by(ProcessingJob.created_at.desc())
            .limit(1)
        )

    def active_for(self, document_id: uuid.UUID) -> ProcessingJob | None:
        return self.s.scalar(
            select(ProcessingJob)
            .where(
                ProcessingJob.document_id == document_id, ProcessingJob.status.in_(("queued", "running", "retrying"))
            )
            .limit(1)
        )

    def counts_by_status(self) -> dict[str, int]:
        rows = self.s.execute(select(ProcessingJob.status, func.count()).group_by(ProcessingJob.status)).all()
        return {status: n for status, n in rows}

    def list_recent(self, limit: int = 50) -> Sequence[ProcessingJob]:
        return self.s.scalars(select(ProcessingJob).order_by(ProcessingJob.created_at.desc()).limit(limit)).all()


class ConversationRepository:
    def __init__(self, session: Session):
        self.s = session

    def create(self, owner_id: uuid.UUID, title: str, project_id: uuid.UUID | None = None) -> Conversation:
        conv = Conversation(owner_id=owner_id, title=title[:200] or "New conversation", project_id=project_id)
        self.s.add(conv)
        self.s.flush()
        return conv

    def get_owned(self, conversation_id: uuid.UUID, owner_id: uuid.UUID) -> Conversation:
        conv = self.s.scalar(
            select(Conversation).where(Conversation.id == conversation_id, Conversation.owner_id == owner_id)
        )
        if conv is None:
            raise NotFound("Conversation not found.")
        return conv

    def list_owned(self, owner_id: uuid.UUID, limit: int = 100) -> Sequence[Conversation]:
        return self.s.scalars(
            select(Conversation)
            .where(Conversation.owner_id == owner_id)
            .order_by(Conversation.updated_at.desc())
            .limit(limit)
        ).all()

    def delete(self, conv: Conversation) -> None:
        self.s.delete(conv)

    def add_message(self, conv: Conversation, **fields) -> Message:
        message = Message(conversation_id=conv.id, **fields)
        self.s.add(message)
        conv.updated_at = utcnow()
        self.s.flush()
        return message

    def messages(self, conv: Conversation) -> Sequence[Message]:
        return self.s.scalars(
            select(Message).where(Message.conversation_id == conv.id).order_by(Message.created_at, Message.id)
        ).all()

    def history(self, conv: Conversation, turns: int) -> list[tuple[str, str]]:
        """The last grounded (question, answer) turns, oldest first: the same rule as the
        Phase 3 in-memory sessions (refusals are not remembered; the standalone question is)."""
        rows = list(self.messages(conv))
        pairs = []
        for i, message in enumerate(rows):
            if message.role == "assistant" and message.grounded and message.status == "complete":
                question = message.standalone_question or (rows[i - 1].content if i else "")
                pairs.append((question, message.content))
        return pairs[-turns:] if turns else []

    def get_message_owned(self, message_id: uuid.UUID, owner_id: uuid.UUID) -> Message:
        message = self.s.scalar(
            select(Message).join(Conversation).where(Message.id == message_id, Conversation.owner_id == owner_id)
        )
        if message is None:
            raise NotFound("Message not found.")
        return message


class ProjectRepository:
    def __init__(self, session: Session):
        self.s = session

    def create(
        self, owner_id: uuid.UUID, name: str, description: str | None, documents: list[Document]
    ) -> ResearchProject:
        exists = self.s.scalar(
            select(ResearchProject).where(ResearchProject.owner_id == owner_id, ResearchProject.name == name)
        )
        if exists:
            raise Conflict("A project with this name already exists.")
        project = ResearchProject(owner_id=owner_id, name=name, description=description, documents=documents)
        self.s.add(project)
        self.s.flush()
        return project

    def get_owned(self, project_id: uuid.UUID, owner_id: uuid.UUID) -> ResearchProject:
        project = self.s.scalar(
            select(ResearchProject).where(ResearchProject.id == project_id, ResearchProject.owner_id == owner_id)
        )
        if project is None:
            raise NotFound("Project not found.")
        return project

    def list_owned(self, owner_id: uuid.UUID) -> Sequence[ResearchProject]:
        return self.s.scalars(
            select(ResearchProject)
            .where(ResearchProject.owner_id == owner_id)
            .order_by(ResearchProject.created_at.desc())
        ).all()

    def delete(self, project: ResearchProject) -> None:
        self.s.delete(project)


class FeedbackRepository:
    def __init__(self, session: Session):
        self.s = session

    def upsert(self, message: Message, user_id: uuid.UUID, rating: int, comment: str | None) -> Feedback:
        existing = self.s.scalar(select(Feedback).where(Feedback.message_id == message.id, Feedback.user_id == user_id))
        if existing:
            existing.rating, existing.comment = rating, comment
            return existing
        feedback = Feedback(message_id=message.id, user_id=user_id, rating=rating, comment=comment)
        self.s.add(feedback)
        self.s.flush()
        return feedback

    def summary(self) -> dict[str, int]:
        rows = self.s.execute(select(Feedback.rating, func.count()).group_by(Feedback.rating)).all()
        return {("up" if rating == 1 else "down"): n for rating, n in rows}


class EvaluationRepository:
    def __init__(self, session: Session):
        self.s = session

    def add(self, name: str, config: dict, metrics: dict) -> EvaluationRun:
        run = EvaluationRun(name=name, config=config, metrics=metrics)
        self.s.add(run)
        self.s.flush()
        return run

    def list(self, limit: int = 50) -> Sequence[EvaluationRun]:
        return self.s.scalars(select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).limit(limit)).all()


def purge_expired_tokens(session: Session) -> int:
    result = cast(CursorResult, session.execute(delete(RefreshToken).where(RefreshToken.expires_at < utcnow())))
    return result.rowcount or 0
