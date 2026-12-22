# For talking to Ollama in /health
import json
import urllib.request

# For one-at-a-time access to the store
import threading
from pathlib import Path

import pymupdf
from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from config import settings
from api.schemas import AskRequest, AskResponse, HealthResponse, UploadResponse
from src.generation.llm import MODEL_NAME, OLLAMA_URL
from src.pipeline.rag_pipeline import INDEX_DIR

router = APIRouter()

RAW_DIR = Path(settings.RAW_DIR)
MAX_UPLOAD_MB = settings.MAX_UPLOAD_MB

# The store isn't safe to change while it's being searched
lock = threading.Lock()


# Files already in the store
def documents(pipeline) -> list[str]:
    return sorted({c["source"] for c in pipeline.store.chunks})


# Is Ollama running, and is the model downloaded?
def check_ollama() -> tuple[bool, bool]:
    try:
        url = OLLAMA_URL.replace("/api/generate", "/api/tags")
        with urllib.request.urlopen(url, timeout=3) as response:
            names = [m["name"] for m in json.loads(response.read())["models"]]
        return True, MODEL_NAME in names
    except Exception:
        return False, False


# Is the server up?
@router.get("/health", response_model=HealthResponse)
def health(request: Request):
    pipeline = request.app.state.pipeline
    ollama, model_ready = check_ollama()
    return HealthResponse(
        status="ok" if ollama and model_ready else "degraded",
        chunks=len(pipeline.store.chunks),
        documents=documents(pipeline),
        ollama=ollama,
        model_ready=model_ready,
    )


# Add a PDF to the store
@router.post("/upload", response_model=UploadResponse)
def upload(request: Request, file: UploadFile = File(...)):
    pipeline = request.app.state.pipeline

    # Keep only the filename, so "../../x.pdf" can't escape the folder
    name = Path(file.filename or "").name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted.")

    # Read at most the limit plus one byte, to detect files that are too big
    limit = int(MAX_UPLOAD_MB * 1024 * 1024)
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")

    # Real PDFs start with %PDF
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "This file is not a valid PDF.")

    # Check it opens BEFORE writing it to disk: on Windows a PDF that fails to open stays
    # locked, so it could not be deleted again (this used to give a 500 and leave the file)
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            doc.page_count
    except Exception as e:
        raise HTTPException(422, f"Could not read this PDF: {e}")

    with lock:
        if name in documents(pipeline):
            raise HTTPException(409, f"{name} is already added.")

        # Save the original, then index it
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        path = RAW_DIR / name
        path.write_bytes(data)
        try:
            added = pipeline.add_pdf(str(path))
        except Exception as e:
            # Don't keep a file we couldn't index (e.g. a scanned PDF with no text)
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            raise HTTPException(422, f"Could not read this PDF: {e}")

        # Save the index, so a restart doesn't embed this file again
        pipeline.save(INDEX_DIR)

        total = len(pipeline.store.chunks)

    return UploadResponse(filename=name, chunks_added=added, total_chunks=total)


# Ask a question about the added PDFs
@router.post("/ask", response_model=AskResponse)
def ask(request: Request, body: AskRequest):
    pipeline = request.app.state.pipeline

    # Metadata filter: every requested file must be in the store
    if body.sources:
        unknown = set(body.sources) - set(documents(pipeline))
        if unknown:
            raise HTTPException(404, f"Not added yet: {', '.join(sorted(unknown))}")

    sessions = request.app.state.sessions

    try:
        with lock:
            history = sessions.history(body.session_id) if body.session_id else None
            result = pipeline.ask(body.question, body.k, body.sources, history)
            # Remember the turn for the next follow-up (not refusals: nothing to refer to).
            # The resolved question is stored, so a chain of follow-ups stays resolvable
            if body.session_id and result["context"]:
                sessions.add(body.session_id, result["standalone_question"], result["answer"])
            return result
    except RuntimeError as e:
        # Ollama isn't running or the model is missing
        raise HTTPException(503, str(e))


# Forget a conversation
@router.delete("/session/{session_id}")
def clear_session(request: Request, session_id: str):
    with lock:
        if not request.app.state.sessions.clear(session_id):
            raise HTTPException(404, "No such session.")
    return {"cleared": session_id}
