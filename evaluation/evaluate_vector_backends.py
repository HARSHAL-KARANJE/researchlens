# FAISS vs Qdrant on the existing retrieval evaluation (evaluation/questions.json, the same
# gold pages as evaluate.py), through the Phase 6 multi-user path:
#   upload -> ingestion (extract, embed, vector DB) -> ScopedCorpus -> the unchanged Retriever
# and, as the reference, the Phase 1-5 single-user RAGPipeline with the same settings.
#
#   python -X utf8 evaluation/evaluate_vector_backends.py [--corpus data/raw/eval]
#
# Real embedding and reranker models; no LLM (retrieval only). The PDFs are only read.
# Everything it builds (SQLite, vectors, copies of the PDFs) goes into a temporary folder
# that is deleted at the end. Writes evaluation/vector_backends_results.md.

import argparse
import json
import platform as host
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import evaluation.evaluate as base  # noqa: E402
from evaluation.common import first_hit, percentile  # noqa: E402

DEPTH = 10
RESULTS = ROOT / "evaluation/vector_backends_results.md"


def metrics(questions, gold, retrieve):
    ranks, times, tops = [], [], {}
    for q in questions:
        start = time.perf_counter()
        results = retrieve(q["question"])
        elapsed = time.perf_counter() - start
        tops[q["id"]] = [(c["source"], c["page"], c["text"][:80]) for c in results[:3]]
        if q["type"] == "unanswerable":
            continue
        times.append(elapsed * 1000)
        ranks.append(first_hit(results, gold[q["id"]]))
    n = len(ranks)
    row = {f"Recall@{k}": sum(r is not None and r <= k for r in ranks) / n for k in (1, 3, 5)}
    row["MRR"] = sum(1 / r for r in ranks if r) / n
    row["p50 ms"] = percentile(times, 0.5)
    row["p95 ms"] = percentile(times, 0.95)
    return row, tops


def build_backend(name: str, folder: Path, pdfs: list[Path]):
    import config.settings as cfg
    from src.cache.cache import Cache, MemoryBackend
    from src.cache.ratelimit import MemoryCounter, RateLimiter, parse_limits
    from src.db import session as db_session
    from src.db.models import Base
    from src.db.repositories import DocumentRepository, UserRepository
    from src.db.session import session_scope
    from src.observability.tracing import Tracer
    from src.services import documents
    from src.services.container import Platform
    from src.services.ingestion import run_ingest
    from src.services.qa import load_scope, scoped_pipeline
    from src.services.resources import Slots
    from src.storage.objects import LocalObjectStore
    from src.vectors.corpus import DocRef

    url = f"sqlite:///{(folder / 'app.db').as_posix()}"
    cfg.DATABASE_URL = url
    Base.metadata.create_all(db_session.configure(url))
    if name == "qdrant":
        from src.vectors.qdrant_index import QdrantVectorIndex

        vectors = QdrantVectorIndex(path=folder / "qdrant", collection="eval")
    else:
        from src.vectors.faiss_index import FaissVectorIndex

        vectors = FaissVectorIndex(folder / "faiss")

    class Collect:
        def __init__(self):
            self.jobs = []

        def submit(self, job_id):
            # Collected here and processed after the uploads, so index time is measured alone
            self.jobs.append(job_id)
            return f"eval-{job_id}"

        def shutdown(self):
            pass

    platform = Platform(
        vectors=vectors,
        objects=LocalObjectStore(folder / "objects"),
        cache=Cache(MemoryBackend(), enabled=False),
        limiter=RateLimiter(MemoryCounter(), parse_limits("")),
        tracer=Tracer(None),
        slots=Slots(retrieval=1, llm=1, llm_timeout=5),
    )
    platform.dispatcher = Collect()
    with session_scope() as s:
        owner = UserRepository(s).create(f"eval-{name}@example.com", "x").id
    started = time.perf_counter()
    for pdf in pdfs:
        documents.upload(platform, owner, pdf.name, pdf.read_bytes())
    for job_id in platform.dispatcher.jobs:
        run_ingest(platform, job_id, 1, final_attempt=True)
    ingest_s = time.perf_counter() - started
    with session_scope() as s:
        refs = [
            DocRef(str(d.id), d.version, d.filename, str(d.indexed_at))
            for d in DocumentRepository(s).owned_ready(owner, None)
        ]
    pipeline = scoped_pipeline(*load_scope(platform, str(owner), refs))
    return platform, pipeline, ingest_s, len(refs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(base.CORPUS))
    args = parser.parse_args()
    base.CORPUS = Path(args.corpus)
    pdfs = sorted(base.CORPUS.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs in {base.CORPUS}")
    questions = json.loads(base.QUESTIONS.read_text(encoding="utf-8"))
    gold, problems = base.find_gold(questions, base.load_pages())
    if problems:
        sys.exit("gold pages missing: " + "; ".join(problems))

    from src.pipeline.rag_pipeline import RAGPipeline

    rows, tops, notes = {}, {}, {}
    started = time.perf_counter()
    print("indexing with the Phase 1-5 pipeline ...", flush=True)
    legacy = RAGPipeline()
    for pdf in pdfs:
        legacy.add_pdf(str(pdf))
    notes["Phase 1-5 pipeline (reference)"] = (time.perf_counter() - started, len(legacy.store.chunks))
    legacy.retriever.retrieve("warm up the models", 3)
    rows["Phase 1-5 pipeline (reference)"], tops["legacy"] = metrics(
        questions, gold, lambda t: legacy.retriever.retrieve(t, DEPTH)
    )

    # ignore_cleanup_errors: on Windows SQLite can hold its file a moment after dispose()
    with tempfile.TemporaryDirectory(prefix="rl-vec-eval-", ignore_cleanup_errors=True) as tmp:
        for name in ("faiss", "qdrant"):
            folder = Path(tmp) / name
            folder.mkdir()
            print(f"indexing with {name} ...", flush=True)
            platform, pipeline, ingest_s, docs = build_backend(name, folder, pdfs)
            label = f"Phase 6 multi-user, {name.upper() if name == 'faiss' else 'Qdrant'}"
            notes[label] = (ingest_s, len(pipeline.store.chunks))
            rows[label], tops[name] = metrics(questions, gold, lambda t, p=pipeline: p.retriever.retrieve(t, DEPTH))
            if name == "qdrant":
                platform.vectors.client.close()
            from src.db.session import engine

            engine().dispose()

    same = {
        other: sum(tops["legacy"][q] == tops[other][q] for q in tops["legacy"]) for other in ("faiss", "qdrant")
    }
    total = len(tops["legacy"])
    lines = [
        "# FAISS vs Qdrant on the retrieval evaluation",
        "",
        f"Run {date.today().isoformat()} on {host.processor() or host.machine()} ({host.system()} {host.release()}), CPU only.",
        f"{len(pdfs)} PDFs, {len(questions)} questions ({sum(q['type'] != 'unanswerable' for q in questions)} answerable), "
        f"default settings (parent-child + sections + hybrid + reranker), top {DEPTH} retrieved.",
        "Search latency is per question (embedding + BM25 + vector search + reranking), in-process.",
        "",
        "| Path | Recall@1 | Recall@3 | Recall@5 | MRR | Search p50 ms | Search p95 ms | Index s | Children |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, row in rows.items():
        ingest_s, children = notes[label]
        lines.append(
            f"| {label} | {row['Recall@1']:.2f} | {row['Recall@3']:.2f} | {row['Recall@5']:.2f} | {row['MRR']:.3f} "
            f"| {row['p50 ms']:.0f} | {row['p95 ms']:.0f} | {ingest_s:.0f} | {children} |"
        )
    lines += [
        "",
        f"Identical top-3 (source, page, text) as the reference: FAISS {same['faiss']}/{total}, "
        f"Qdrant {same['qdrant']}/{total} questions.",
        "",
        "Index time for the Phase 6 rows includes the upload (hashing, object storage, database rows).",
        "Qdrant here is the embedded (in-process) mode with exact search; a Qdrant server adds a",
        "network hop per search and was not measured (no Docker on the test machine).",
        "",
    ]
    RESULTS.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
