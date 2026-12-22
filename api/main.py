# For running code at startup
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.routes import RAW_DIR, router
from src.pipeline.rag_pipeline import INDEX_DIR, RAGPipeline


# Runs once when the server starts
@asynccontextmanager
async def lifespan(app: FastAPI):
    # One pipeline for the whole server, so the models load only once
    pipeline = RAGPipeline()

    # Load the saved index, and index only PDFs in data/raw that are new or changed
    loaded, added = pipeline.sync_folder(str(RAW_DIR), INDEX_DIR)
    print(f"Index {'loaded from ' + INDEX_DIR if loaded else 'built'}; "
          f"newly indexed: {added or 'none'}; {len(pipeline.store.chunks)} chunks")

    app.state.pipeline = pipeline
    yield


app = FastAPI(title="ResearchLens", lifespan=lifespan)
app.include_router(router)
