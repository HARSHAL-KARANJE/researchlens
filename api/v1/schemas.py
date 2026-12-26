# Request and response models for /api/v1 (Pydantic v2).

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

import config.settings as cfg


class _Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# --- auth ---


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=256)
    display_name: str | None = Field(default=None, max_length=120)

    @field_validator("password")
    @classmethod
    def strong_enough(cls, value: str) -> str:
        if len(value) < cfg.PASSWORD_MIN_LENGTH:
            raise ValueError(f"password must be at least {cfg.PASSWORD_MIN_LENGTH} characters")
        if value.lower() == value or value.upper() == value or not any(c.isdigit() for c in value):
            raise ValueError("password needs upper- and lower-case letters and a digit")
        return value


class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=256)


class RefreshIn(BaseModel):
    refresh_token: str | None = Field(default=None, max_length=512)


class UserOut(_Out):
    id: uuid.UUID
    email: str
    display_name: str | None = None
    role: str
    is_active: bool
    created_at: datetime


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"  # noqa: S105 (the OAuth token type, not a secret)
    expires_in: int
    # Also set as an httpOnly cookie for the browser; returned here for API clients
    refresh_token: str
    user: UserOut


# --- documents ---


class JobOut(_Out):
    id: uuid.UUID
    document_id: uuid.UUID
    kind: str
    status: str
    stage: str | None
    progress: int
    attempts: int
    error: str | None
    trace: list | None = None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class DocumentOut(_Out):
    id: uuid.UUID
    filename: str
    sha256: str
    size_bytes: int
    page_count: int | None
    status: str
    chunk_count: int
    error: str | None
    created_at: datetime
    indexed_at: datetime | None


class UploadOut(BaseModel):
    document: DocumentOut
    job: JobOut | None
    duplicate: bool


# --- chat ---


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    conversation_id: uuid.UUID | None = None
    # The documents to search (leave out: all of yours that are ready)
    document_ids: list[uuid.UUID] | None = Field(default=None, max_length=100)
    k: int = Field(default=cfg.TOP_K, ge=1, le=10)
    use_cache: bool = True

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class SearchIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    document_ids: list[uuid.UUID] | None = Field(default=None, max_length=100)
    k: int = Field(default=5, ge=1, le=20)


class MessageOut(_Out):
    id: uuid.UUID
    role: str
    content: str
    standalone_question: str | None
    sources: list | None
    retrieved: list | None
    document_ids: list | None
    cited: bool | None
    grounded: bool
    status: str
    stats: dict | None
    created_at: datetime


class ConversationOut(_Out):
    id: uuid.UUID
    title: str
    project_id: uuid.UUID | None
    created_at: datetime
    updated_at: datetime


class ConversationDetail(ConversationOut):
    messages: list[MessageOut]


class FeedbackIn(BaseModel):
    rating: int = Field(ge=-1, le=1)
    comment: str | None = Field(default=None, max_length=2000)

    @field_validator("rating")
    @classmethod
    def not_zero(cls, value: int) -> int:
        if value == 0:
            raise ValueError("rating must be -1 or 1")
        return value


# --- projects ---


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=5000)
    document_ids: list[uuid.UUID] = Field(default_factory=list, max_length=200)


class ProjectOut(_Out):
    id: uuid.UUID
    name: str
    description: str | None
    created_at: datetime
    document_ids: list[uuid.UUID] = []


# --- admin ---


class UserPatch(BaseModel):
    role: str | None = Field(default=None, pattern="^(user|admin)$")
    is_active: bool | None = None


class EvaluationIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    config: dict
    metrics: dict
