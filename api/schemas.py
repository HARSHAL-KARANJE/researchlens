# Pydantic checks that requests and responses have the right shape
from pydantic import BaseModel, Field


# What the client sends to /ask
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=3, ge=1, le=10)  # how many chunks to retrieve
    # Only search these files, e.g. ["bert.pdf"] (leave out to search all)
    sources: list[str] | None = Field(default=None, max_length=50)


# One supporting page, with the sentence as proof
class Source(BaseModel):
    source: str
    page: int
    quote: str
    score: float
    section: str | None = None  # e.g. "3.2 Attention", if the PDF has headings


# What /ask sends back
class AskResponse(BaseModel):
    answer: str
    cited: bool  # True if the answer cites a real page itself
    sources: list[Source]
    retrieved: list[Source]  # found, but not cited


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
