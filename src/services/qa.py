# Question answering for one user, as a stream of events (Server-Sent Events in the API).
#
#   meta       conversation and message ids
#   progress   stage: retrieving -> generating -> verifying
#   evidence   the passages found (the user's own documents), before the answer
#   token      a piece of the DRAFT answer, marked draft=true: not yet checked
#   final      the VERIFIED answer: citations that do not point to a retrieved page are
#              removed (the Phase 1 rule), each source page gets its supporting quote
#   workflow   the steps done so far (src/services/workflow.py): what ran, with which
#              technology, and what it found; sent again each time a step is added
#   error      code + message (e.g. llm_unavailable, busy)
#
# The retrieval steps are the Phase 1-5 RAGPipeline code (memory rewrite, hybrid search,
# RRF, reranking, parent-child, routing / decomposition / corrective if switched on), run on
# a ScopedCorpus: only the asking user's selected, ready documents.

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import config.settings as cfg
from src.agent.memory import CITATION as HISTORY_CITATION
from src.cache.cache import Cache
from src.core.errors import AppError
from src.db.repositories import ConversationRepository, DocumentRepository
from src.db.session import session_scope
from src.generation import streaming
from src.generation.compressor import compress
from src.generation.prompt_builder import build_prompt
from src.observability import metrics
from src.observability.tracing import hash_user
from src.pipeline.rag_pipeline import CITATION, RAGPipeline, build_sources, check_citations
from src.retrieval.bm25_store import BM25Store
from src.retrieval.retriever import Retriever
from src.services import workflow
from src.utils.logger import get_logger
from src.vectors.corpus import CorpusCache, DocRef, ScopedCorpus

log = get_logger("qa")

REFUSAL = "I don't know based on the given documents."
NO_DOCUMENTS = "There are no ready documents to search. Upload a PDF and wait until it is processed."

# The retrieval settings an answer depends on (part of every cache key)
FLAGS = (
    ("hybrid", True),
    ("rerank", True),
    ("sections", True),
    ("compress", False),
    ("rewrite", None),
    ("corrective", cfg.CORRECTIVE),
    ("decompose", cfg.DECOMPOSE),
    ("route", cfg.ROUTE),
)
MODELS = (
    cfg.EMBEDDING_MODEL,
    cfg.RERANKER_MODEL,
    cfg.LLM_MODEL,
    cfg.LLM_TEMPERATURE,
    cfg.LLM_NUM_CTX,
    cfg.TOP_K,
    cfg.RERANK_MIN,
    cfg.MIN_SCORE,
    cfg.POOL,
)
CACHE_VERSION = 1


@dataclass
class AskInput:
    question: str
    conversation_id: uuid.UUID | None = None
    document_ids: list[uuid.UUID] | None = None
    k: int = cfg.TOP_K
    use_cache: bool = True


def event(name: str, **data) -> dict:
    return {"event": name, "data": data}


def scoped_pipeline(corpus: ScopedCorpus, bm25: BM25Store | None) -> RAGPipeline:
    """A RAGPipeline whose store is the user's ScopedCorpus. Built per request (cheap: the
    models behind it are process-wide singletons), so concurrent requests share nothing
    mutable."""
    flags: dict[str, Any] = dict(FLAGS)
    pipeline = RAGPipeline(
        hybrid=flags["hybrid"],
        rerank=flags["rerank"],
        parent_child=corpus.has_parents,
        sections=flags["sections"],
        compress=flags["compress"],
        rewrite=flags["rewrite"],
        corrective=flags["corrective"],
        decompose=flags["decompose"],
        route=flags["route"],
    )
    pipeline.store = corpus  # type: ignore[assignment]
    pipeline.bm25 = bm25
    pipeline.parents = corpus.parents if corpus.has_parents else None
    pipeline.retriever = Retriever(corpus, bm25, pipeline.reranker, pipeline.parents)  # type: ignore[arg-type]
    pipeline.files = {d.filename: d.version for d in corpus.documents}
    return pipeline


def load_scope(platform, owner_id: str, refs: list[DocRef]) -> tuple[ScopedCorpus, BM25Store | None]:
    key = CorpusCache.key(owner_id, refs, FLAGS)
    entry = platform.corpora.get(key)
    metrics.CACHE_REQUESTS.labels(cache="corpus", result="hit" if entry else "miss").inc()
    if entry is None:
        corpus = ScopedCorpus(platform.vectors, owner_id, refs)
        bm25 = None
        if corpus.chunks:
            bm25 = BM25Store()
            bm25.add(corpus.chunks)
        entry = (corpus, bm25)
        platform.corpora.put(key, entry)
    return entry


def _prepare(owner_id: uuid.UUID, inp: AskInput):
    with session_scope() as s:
        convs, docs = ConversationRepository(s), DocumentRepository(s)
        conv = (
            convs.get_owned(inp.conversation_id, owner_id)
            if inp.conversation_id
            else convs.create(owner_id, inp.question[:80])
        )
        selected = docs.owned_ready(owner_id, inp.document_ids)
        history = [
            (q, HISTORY_CITATION.sub("", a).strip()[: cfg.MEMORY_ANSWER_CHARS])
            for q, a in convs.history(conv, cfg.MEMORY_MAX_TURNS)
        ]
        user_message = convs.add_message(
            conv, role="user", content=inp.question, document_ids=[str(d.id) for d in selected]
        )
        refs = [
            DocRef(str(d.id), d.version, d.filename, d.indexed_at.isoformat() if d.indexed_at else "") for d in selected
        ]
        return conv.id, user_message.id, refs, history


def _save_answer(conversation_id: uuid.UUID, owner_id: uuid.UUID, **fields) -> uuid.UUID:
    with session_scope() as s:
        convs = ConversationRepository(s)
        conv = convs.get_owned(conversation_id, owner_id)
        return convs.add_message(conv, role="assistant", **fields).id


def cache_scope(owner_id: str, refs: list[DocRef], question: str, history: list, k: int) -> dict:
    return {
        "v": CACHE_VERSION,
        "owner": owner_id,
        "docs": [(d.id, d.version, d.indexed_at) for d in refs],
        "question": question,
        "history": history,
        "k": k,
        "flags": FLAGS,
        "models": MODELS,
    }


def _evidence(chunks: list[dict]) -> list[dict]:
    return [
        {
            "source": c["source"],
            "page": c["page"],
            "section": c.get("section") or None,
            "document_id": c.get("document_id"),
            "score": round(float(c.get("rerank", c["score"])), 4),
        }
        for c in chunks
    ]


def _verify(draft: str, chunks: list[dict]) -> dict:
    answer, cited = check_citations(draft, chunks)
    pages = list(dict.fromkeys((c["source"], c["page"]) for c in chunks))
    if cited:
        sources = build_sources(cited, chunks, answer)
        retrieved = build_sources([p for p in pages if p not in cited], chunks, answer)
    else:
        sources, retrieved = build_sources(pages, chunks, answer), []
    doc_of = {c["source"]: c.get("document_id") for c in chunks}
    for s in sources + retrieved:
        s["document_id"] = doc_of.get(s["source"])
    removed = len(CITATION.findall(draft)) - len(CITATION.findall(answer))
    return {
        "answer": answer,
        "sources": sources,
        "retrieved": retrieved,
        "cited": bool(cited),
        "verification": {
            "citations_checked": True,
            "removed_citations": removed,
            "cited_pages": [{"source": s, "page": p} for s, p in cited],
            "note": "Every citation points to a page that was retrieved and given to the model; "
            "the meaning of each sentence is not checked by a model.",
        },
    }


async def answer_events(
    platform, owner_id: uuid.UUID, inp: AskInput, is_disconnected: Callable[[], Awaitable[bool]] | None = None
) -> AsyncIterator[dict]:
    started = time.perf_counter()
    owner = str(owner_id)
    slots = platform.slots
    tracer = platform.tracer

    # 0. Conversation, documents (ownership checked in the queries), history, user message
    conversation_id, user_message_id, refs, history = await asyncio.to_thread(_prepare, owner_id, inp)
    yield event(
        "meta",
        conversation_id=str(conversation_id),
        user_message_id=str(user_message_id),
        documents=[{"id": d.id, "filename": d.filename} for d in refs],
    )

    flow: list[dict] = []

    def flow_event() -> dict:
        return event("workflow", steps=[dict(f) for f in flow])

    with tracer.span(
        "ask", user=hash_user(owner), documents=len(refs), history_turns=len(history), input=inp.question
    ) as root:
        if not refs:
            message_id = await asyncio.to_thread(
                _save_answer,
                conversation_id,
                owner_id,
                content=NO_DOCUMENTS,
                grounded=False,
                cited=False,
                sources=[],
                retrieved=[],
            )
            metrics.ANSWERS.labels(outcome="refused").inc()
            yield event(
                "final",
                message_id=str(message_id),
                answer=NO_DOCUMENTS,
                sources=[],
                retrieved=[],
                cited=False,
                refused=True,
                cached=False,
                verification=None,
                stats={},
            )
            return

        # 1. Cached answer for exactly this scope?
        key = Cache.answer_key(owner, cache_scope(owner, refs, inp.question, history, inp.k))
        cached = platform.cache.get_json("answer", key) if inp.use_cache else None
        if cached is not None:
            flow = [workflow.answer_cache(True)] + [f for f in cached.get("workflow") or [] if f["id"] != "cache"]
            cached = {**cached, "workflow": flow}
            message_id = await asyncio.to_thread(
                _save_answer,
                conversation_id,
                owner_id,
                content=cached["answer"],
                standalone_question=cached.get("standalone_question"),
                sources=cached["sources"],
                retrieved=cached["retrieved"],
                cited=cached["cited"],
                grounded=not cached.get("refused"),
                stats={"cached": True, "workflow": flow, "confidence": cached.get("confidence")},
            )
            metrics.ANSWERS.labels(outcome="cached").inc()
            root.update(cached=True)
            yield event(
                "final",
                message_id=str(message_id),
                benchmark=workflow.BENCHMARK,
                **{**cached, "cached": True, "stats": {"total_ms": round(1000 * (time.perf_counter() - started), 1)}},
            )
            return

        cache_step = workflow.answer_cache(False)
        if not inp.use_cache:
            cache_step["status"] = "skipped"
        flow.append(cache_step)

        # 2. Retrieve (blocking model work in a worker thread, bounded)
        yield event("progress", stage="retrieving")
        yield flow_event()
        with tracer.span("retrieval", parent=root, as_type="retriever", backend=platform.vectors.name) as span:

            def retrieve():
                corpus, bm25 = load_scope(platform, owner, refs)
                if not corpus.chunks:
                    return None, {
                        "question": inp.question,
                        "chunks": [],
                        "trace": [],
                        "searches": [],
                        "stats": {"llm_calls": 0, "retrieval_ms": 0, "rerank_ms": 0},
                    }
                pipeline = scoped_pipeline(corpus, bm25)
                return pipeline, pipeline.retrieve_context(inp.question, inp.k, None, history)

            try:
                pipeline, found = await slots.run_cpu(retrieve)
            except RuntimeError as e:
                raise AppError(str(e)) from e
            chunks, trace, standalone = found["chunks"], found["trace"], found["question"]
            span.update(
                chunks=len(chunks),
                steps=[s["step"] for s in trace],
                trace=trace,
                rewritten=standalone != inp.question,
                chunk_ids=[c.get("chunk_id") for c in chunks],
                rerank_ms=round(found["stats"]["rerank_ms"], 1),
            )
        retrieval_s = found["stats"]["retrieval_ms"] / 1000
        metrics.RETRIEVAL_LATENCY.labels(backend=platform.vectors.name).observe(retrieval_s)
        metrics.RERANK_LATENCY.observe(found["stats"]["rerank_ms"] / 1000)
        stats = {
            "retrieval_ms": round(found["stats"]["retrieval_ms"], 1),
            "rerank_ms": round(found["stats"]["rerank_ms"], 1),
            "llm_calls": found["stats"]["llm_calls"],
        }
        memory_step = workflow.answer_memory(inp.question, standalone, len(history))
        if memory_step is not None:
            flow.append(memory_step)
        flow.extend(workflow.answer_retrieval(found, platform))
        yield flow_event()

        if not chunks:
            flow.append(workflow.answer_refused())
            signal = workflow.confidence([], None)
            result = {
                "answer": REFUSAL,
                "sources": [],
                "retrieved": [],
                "cited": False,
                "refused": True,
                "standalone_question": standalone,
                "trace": trace,
                "verification": None,
                "workflow": flow,
                "confidence": signal,
            }
            message_id = await asyncio.to_thread(
                _save_answer,
                conversation_id,
                owner_id,
                content=REFUSAL,
                standalone_question=standalone,
                sources=[],
                retrieved=[],
                cited=False,
                grounded=False,
                stats={**stats, "workflow": flow, "confidence": signal},
            )
            platform.cache.set_json("answer", key, result)
            metrics.ANSWERS.labels(outcome="refused").inc()
            stats["total_ms"] = round(1000 * (time.perf_counter() - started), 1)
            yield event(
                "final", message_id=str(message_id), cached=False, stats=stats, benchmark=workflow.BENCHMARK, **result
            )
            return

        yield event("evidence", standalone_question=standalone, trace=trace, passages=_evidence(chunks))
        if pipeline is not None and pipeline.compress:
            chunks = await slots.run_cpu(compress, standalone, chunks)
        prompt = build_prompt(standalone, chunks)
        flow.append(workflow.answer_prompt(prompt, len(chunks), bool(pipeline is not None and pipeline.compress)))
        flow.append(workflow.answer_llm(cfg.LLM_MODEL, 0, None, {}, status="running"))

        # 3. Generate, streaming the draft
        draft, usage, first_token = [], {}, None
        cancelled = False
        yield event("progress", stage="generating")
        yield flow_event()
        gen_started = time.perf_counter()
        with tracer.span(
            "generation", parent=root, as_type="generation", model=cfg.LLM_MODEL, input=prompt
        ) as gen_span:
            try:
                async with slots.llm_slot():
                    async for piece in streaming.stream_generate(prompt):
                        if piece.get("done"):
                            usage = piece
                            break
                        if first_token is None:
                            first_token = time.perf_counter() - gen_started
                        draft.append(piece["text"])
                        yield event("token", text=piece["text"], draft=True)
                        if is_disconnected is not None and await is_disconnected():
                            cancelled = True
                            break
            except (asyncio.CancelledError, GeneratorExit):
                cancelled = True
                raise
            except RuntimeError as e:
                metrics.ANSWERS.labels(outcome="failed").inc()
                gen_span.update(level="ERROR", status_message=str(e)[:200])
                flow[-1] = workflow.answer_llm(
                    cfg.LLM_MODEL, 1000 * (time.perf_counter() - gen_started), None, {}, "failed"
                )
                flow[-1]["details"]["error"] = str(e)[:300]
                await asyncio.to_thread(
                    _save_answer,
                    conversation_id,
                    owner_id,
                    content="".join(draft),
                    standalone_question=standalone,
                    status="failed",
                    grounded=False,
                    stats={**stats, "error": str(e)[:300], "workflow": flow},
                )
                yield flow_event()
                yield event("error", code="llm_unavailable", message=str(e))
                return
            finally:
                if cancelled:
                    # Saved synchronously: this may run while the request task is being cancelled
                    _save_answer(
                        conversation_id,
                        owner_id,
                        content="".join(draft),
                        standalone_question=standalone,
                        status="cancelled",
                        grounded=False,
                        stats=stats,
                    )
                    metrics.ANSWERS.labels(outcome="cancelled").inc()
            generation_s = time.perf_counter() - gen_started
            tokens = {
                k: v for k, v in (("input", usage.get("prompt_tokens")), ("output", usage.get("output_tokens"))) if v
            }
            gen_span.update(
                output="".join(draft), usage_details=tokens, first_token_ms=round(1000 * (first_token or 0), 1)
            )
        if cancelled:
            return
        metrics.GENERATION_LATENCY.labels(model=cfg.LLM_MODEL).observe(generation_s)
        if first_token is not None:
            metrics.TIME_TO_FIRST_TOKEN.labels(model=cfg.LLM_MODEL).observe(first_token)
        for kind, n in tokens.items():
            metrics.LLM_TOKENS.labels(model=cfg.LLM_MODEL, kind=kind).inc(n)
        stats.update(
            generation_ms=round(1000 * generation_s, 1),
            llm_calls=stats["llm_calls"] + 1,
            first_token_ms=round(1000 * (first_token or 0), 1),
            tokens=tokens,
        )
        flow[-1] = workflow.answer_llm(cfg.LLM_MODEL, stats["generation_ms"], stats["first_token_ms"], tokens)

        # 4. Verify citations, attach quotes (embeds sentences: CPU, in a thread)
        yield event("progress", stage="verifying")
        yield flow_event()
        verify_started = time.perf_counter()
        with tracer.span("verification", parent=root, as_type="guardrail") as vspan:
            verified = await slots.run_cpu(_verify, "".join(draft).strip(), chunks)
            vspan.update(
                cited=verified["cited"],
                removed=verified["verification"]["removed_citations"],
                sources=len(verified["sources"]),
            )
        flow.append(workflow.answer_verify(verified, 1000 * (time.perf_counter() - verify_started)))
        signal = workflow.confidence(chunks, verified)
        stats["total_ms"] = round(1000 * (time.perf_counter() - started), 1)
        result = {
            **verified,
            "refused": False,
            "standalone_question": standalone,
            "trace": trace,
            "workflow": flow,
            "confidence": signal,
        }
        message_id = await asyncio.to_thread(
            _save_answer,
            conversation_id,
            owner_id,
            content=verified["answer"],
            standalone_question=standalone,
            sources=verified["sources"],
            retrieved=verified["retrieved"],
            cited=verified["cited"],
            grounded=True,
            stats={**stats, "workflow": flow, "confidence": signal},
        )
        platform.cache.set_json("answer", key, result)
        metrics.ANSWERS.labels(outcome="cited" if verified["cited"] else "uncited").inc()
        root.update(output=verified["answer"], cited=verified["cited"], total_ms=stats["total_ms"])
        log.info(
            "answer",
            extra={
                "fields": {
                    "backend": platform.vectors.name,
                    "documents": len(refs),
                    "chunks": len(chunks),
                    "cited": verified["cited"],
                    **stats,
                }
            },
        )
        yield event(
            "final", message_id=str(message_id), cached=False, stats=stats, benchmark=workflow.BENCHMARK, **result
        )


async def answer(platform, owner_id: uuid.UUID, inp: AskInput) -> dict:
    """The non-streaming form: the final event (or raises on an error event)."""
    meta: dict = {}
    async for e in answer_events(platform, owner_id, inp):
        if e["event"] == "meta":
            meta = e["data"]
        elif e["event"] == "final":
            return {**e["data"], "conversation_id": meta.get("conversation_id")}
        elif e["event"] == "error":
            from src.core.errors import Unavailable

            raise Unavailable(e["data"]["message"])
    raise AppError("no answer produced")


def search(platform, owner_id: uuid.UUID, question: str, document_ids: list[uuid.UUID] | None, k: int) -> dict:
    """Retrieval only (no LLM): the evidence a question would be answered from."""
    with session_scope() as s:
        selected = DocumentRepository(s).owned_ready(owner_id, document_ids)
        refs = [
            DocRef(str(d.id), d.version, d.filename, d.indexed_at.isoformat() if d.indexed_at else "") for d in selected
        ]
    if not refs:
        return {"question": question, "passages": [], "trace": []}
    corpus, bm25 = load_scope(platform, str(owner_id), refs)
    if not corpus.chunks:
        return {"question": question, "passages": [], "trace": []}
    started = time.perf_counter()
    found = scoped_pipeline(corpus, bm25).retrieve_context(question, k)
    metrics.RETRIEVAL_LATENCY.labels(backend=platform.vectors.name).observe(time.perf_counter() - started)
    return {
        "question": found["question"],
        "trace": found["trace"],
        "stats": found["stats"],
        "workflow": workflow.answer_retrieval(found, platform),
        "passages": [{**p, "text": c["text"]} for p, c in zip(_evidence(found["chunks"]), found["chunks"])],
    }
