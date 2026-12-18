# For running code at startup
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from api.routes import RAW_DIR, router
from src.pipeline.rag_pipeline import RAGPipeline


# Runs once when the server starts
@asynccontextmanager
async def lifespan(app: FastAPI):
    # One pipeline for the whole server, so the models load only once
    pipeline = RAGPipeline()

    # Index the PDFs already in data/raw, because the store is in memory
    for pdf in sorted(Path(RAW_DIR).glob("*.pdf")):
        try:
            count = pipeline.add_pdf(str(pdf))
            print(f"Indexed {pdf.name}: {count} chunks")
        except Exception as e:
            print(f"Skipped {pdf.name}: {e}")

    app.state.pipeline = pipeline
    yield


app = FastAPI(title="ResearchLens", lifespan=lifespan)
app.include_router(router)
