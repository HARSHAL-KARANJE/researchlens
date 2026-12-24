# Pydantic checks that requests and responses have the right shape
from pydantic import BaseModel, Field, field_validator


# What the client sends to /ask
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=3, ge=1, le=10)  # how many chunks to retrieve
    # Only search these files, e.g. ["bert.pdf"] (leave out to search all)
    sources: list[str] | None = Field(default=None, max_length=50)
    # Same id on every question of one conversation, so follow-ups work
    # ("What about its dropout rate?"). Leave out for a single question
    session_id: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")

    # "   " is not a question
    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


# One supporting page, with the sentence as proof
class Source(BaseModel):
    source: str
    page: int
    quote: str
    score: float
    section: str | None = None  # e.g. "3.2 Attention", if the PDF has headings
    labels: list[str] = []      # tables / figures among the evidence, e.g. ["Table 2"] (Phase 4)


# What /ask sends back
class AskResponse(BaseModel):
    answer: str
    cited: bool  # True if the answer cites a real page itself
    sources: list[Source]
    retrieved: list[Source]  # found, but not cited
    # The question that was really searched; differs from yours for a follow-up
    standalone_question: str | None = None
    # What ran (memory, decompose, route, retrieve, retries, fallbacks), in order
    trace: list[dict] = []
    # LLM calls and timings (ms) for this question
    stats: dict | None = None


# What /upload sends back
class UploadResponse(BaseModel):
    filename: str
    chunks_added: int
    total_chunks: int


# What /health sends back
class HealthResponse(BaseModel):
    status: str
    chunks: int
    documents: list[str]
    ollama: bool  # is Ollama reachable
    model_ready: bool  # is the model downloaded
