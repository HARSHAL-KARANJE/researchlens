# The workflow trace: what a document goes through when it is indexed, and what a question
# goes through when it is answered, as a list of steps the UI can show.
#
# Each step:
#   {"id", "title", "tech", "what", "status", "ms", "details": {...}, "items": [...]}
#     id       stable name (parse, embed, vector_search, rerank, llm, ...)
#     title    short label
#     tech     the technology used (PyMuPDF, bge-small-en-v1.5, FAISS, BM25Okapi, ...)
#     what     one sentence: what the step does and why
#     status   done | running | skipped | failed | hit | miss
#     ms       time taken (None if not measured)
#     details  the numbers of this run (pages, chunks, scores, threshold, ...)
#     items    optional list of candidates (source, page, section, score)
#
# This module only DESCRIBES what already happened; nothing here changes retrieval or
# generation. The descriptions are fixed text; the numbers come from the run itself.

from __future__ import annotations

from typing import Any

import config.settings as cfg

# --- Offline benchmark numbers (measured once on the evaluation set, not per answer) ---
# They are shown next to an answer as "how well this pipeline did on a labelled test set",
# never as the accuracy of the answer on screen.
BENCHMARK: dict[str, Any] = {
    "label": "Offline benchmark, not this answer",
    "note": "Measured once on a labelled test set (5 papers, 68 questions). They describe the "
    "pipeline, not the answer above; a single answer has no measured accuracy.",
    "retrieval": {
        "source": "evaluation/vector_backends_results.md (2026-12-24)",
        "recall_at_1": 0.51,
        "recall_at_3": 0.83,
        "recall_at_5": 0.89,
        "mrr": 0.678,
        "meaning": "Recall@3 = the page with the answer was among the top 3 passages; "
        "MRR = 1 / the rank of the first correct page, averaged.",
    },
    "answers": {
        "source": "evaluation/answer_results.md (2026-12-22, llama3.2:3b, parent-child + sections)",
        "answered": 0.85,
        "correct": 0.70,
        "correct_when_answered": 0.82,
        "unanswerable_refused": 1.0,
        "refusal_accuracy": 0.88,
        "invented_number": 0.09,
        "meaning": "Correct = the answer contains the expected key fact (lenient: one term).",
    },
}


def step(
    id: str,
    title: str,
    tech: str,
    what: str,
    status: str = "done",
    ms: float | None = None,
    details: dict | None = None,
    items: list | None = None,
) -> dict:
    out: dict[str, Any] = {
        "id": id,
        "title": title,
        "tech": tech,
        "what": what,
        "status": status,
        "ms": None if ms is None else round(float(ms), 1),
        "details": details or {},
    }
    if items:
        out["items"] = items
    return out


# ---------------------------------------------------------------- ingestion


def storage_tech(platform) -> tuple[str, str]:
    """(technology, where the original PDF is kept)."""
    objects = platform.objects
    if hasattr(objects, "bucket"):
        return "S3-compatible object storage", f"bucket {objects.bucket}"
    root = getattr(objects, "root", None)
    return "Local file storage", f"folder {root}" if root else "local folder"


def vector_tech(platform) -> tuple[str, str]:
    """(technology, where the vectors are kept)."""
    vectors = platform.vectors
    if vectors.name == "qdrant":
        return "Qdrant (vector database)", f"collection {getattr(vectors, 'collection', '?')}"
    root = getattr(vectors, "root", None)
    return "FAISS (local index files)", f"folder {root}" if root else "local folder"


def ingest_stored(platform, filename: str, size_bytes: int | None, ms: float | None) -> dict:
    tech, where = storage_tech(platform)
    return step(
        "stored",
        "Original PDF stored",
        tech,
        "The uploaded file is kept unchanged, so it can be shown in the viewer and re-indexed later.",
        ms=ms,
        details={"file": filename, "bytes": size_bytes, "stored_in": where},
    )


def ingest_parse(info: dict) -> dict:
    tech = "PyMuPDF" + (" + RapidOCR (local OCR)" if info.get("ocr") else "")
    return step(
        "parse",
        "Read the PDF",
        tech,
        "Text is read page by page; scanned pages are read with OCR, and tables and figure "
        "captions are pulled out so they can be searched too.",
        ms=info.get("ms"),
        details={
            "pages": info.get("pages"),
            "ocr_pages": info.get("ocr_pages"),
            "tables": info.get("tables"),
            "figures": info.get("figures"),
        },
    )


def ingest_sections(info: dict) -> dict:
    return step(
        "sections",
        "Split into sections",
        "Heading detection (rules)",
        "Pages are split at headings (Abstract, Introduction, Method...), so every chunk knows "
        "which section it came from. The title is added to the text that is searched.",
        status="skipped" if info.get("skipped") else "done",
        ms=info.get("ms"),
        details={"sections": info.get("count"), "titles": info.get("titles")},
    )


def ingest_chunk(info: dict) -> dict:
    if info.get("parent_child"):
        what = (
            f"Parent-child chunking: big parents (~{info.get('parent_size')} words) keep the "
            f"context the LLM reads; small children (~{info.get('child_size')} words, "
            f"{info.get('overlap')} overlap) are what gets searched, so matches are precise."
        )
        tech = "Parent-child chunking"
    else:
        what = f"Fixed-size chunks of ~{info.get('child_size')} words with {info.get('overlap')} words overlap."
        tech = "Fixed-size chunking"
    return step(
        "chunk",
        "Cut into chunks",
        tech,
        what,
        ms=info.get("ms"),
        details={
            "parents": info.get("parents"),
            "children_searched": info.get("children"),
            "parent_words": info.get("parent_size"),
            "child_words": info.get("child_size"),
            "overlap_words": info.get("overlap"),
        },
    )


def ingest_embed(chunks: int, done: int, ms: float | None, running: bool, batch: int) -> dict:
    return step(
        "embed",
        "Turn chunks into vectors",
        f"{cfg.EMBEDDING_MODEL} (sentence-transformers, local CPU)",
        "Each child chunk (with its section title) becomes a 384-number vector; chunks with a "
        "similar meaning get similar vectors, which is what makes meaning-based search work.",
        status="running" if running else "done",
        ms=ms,
        details={
            "chunks": chunks,
            "embedded": done,
            "dimensions": 384,
            "batch_size": batch,
            "normalized": True,
        },
    )


def ingest_index(platform, records: int, ms: float | None, running: bool) -> dict:
    tech, where = vector_tech(platform)
    return step(
        "index",
        "Store in the vector index",
        tech,
        "The vectors are written with their text, page, section and owner, replacing any older "
        "version of this document. Searches later only see the owner's own documents.",
        status="running" if running else "done",
        ms=ms,
        details={"records": records, "stored_in": where, "similarity": "cosine (inner product of normalized vectors)"},
    )


def ingest_bm25_note() -> dict:
    return step(
        "bm25",
        "Keyword index (BM25)",
        "BM25Okapi (rank-bm25), in memory",
        "Not built at upload: when you ask, a keyword index is built in memory over the documents "
        "you search, and cached until they change.",
        status="skipped",
        details={"built": "at question time, per selection of documents"},
    )


def ingest_ready(chunks: int, seconds: float) -> dict:
    return step(
        "ready",
        "Ready to search",
        "PostgreSQL / SQLite (metadata)",
        "The document row is marked ready with its chunk count and the index settings used.",
        ms=1000 * seconds,
        details={"chunks": chunks},
    )


# ---------------------------------------------------------------- answering


def _round(value) -> float | None:
    return None if value is None else round(float(value), 4)


def answer_cache(hit: bool) -> dict:
    return step(
        "cache",
        "Answer cache",
        "Redis (or in-memory) cache",
        "The same question on the same documents, settings and models was answered before? "
        "Then that verified answer is returned without searching or generating again.",
        status="hit" if hit else "miss",
    )


def answer_memory(asked: str, standalone: str, history_turns: int) -> dict | None:
    if not history_turns:
        return None
    rewritten = asked != standalone
    return step(
        "memory",
        "Conversation memory",
        f"{cfg.LLM_MODEL} (query rewrite)",
        "A follow-up like 'what about its results?' is rewritten into a standalone question "
        "using the earlier turns, so the search knows what 'its' means.",
        status="done" if rewritten else "skipped",
        details={"history_turns": history_turns, "rewritten": rewritten, "searched_question": standalone},
    )


# Optional strategies (off by default) that leave a step in the pipeline trace
OPTIONAL_STEPS = {
    "route": ("Routed to a document", "The question names one document, so only that one was searched first."),
    "route-fallback": (
        "Routing fallback",
        "The routed document had nothing relevant, so all allowed ones were searched.",
    ),
    "multi-query": (
        "Corrective retry: rephrasings",
        "The first search was weak, so the LLM rephrased the question and it was searched again.",
    ),
    "hyde": (
        "Corrective retry: HyDE",
        "Still weak, so the LLM wrote a hypothetical answer passage and that was searched too.",
    ),
    "decompose": ("Split into sub-questions", "A many-part question was split; each part was searched on its own."),
}


def answer_retrieval(found: dict, platform) -> list[dict]:
    """The search stages, from the retriever's reports (the first search is the user's
    question; later ones come from routing fallback / decomposition / corrective retries)."""
    searches = found.get("searches") or []
    steps: list[dict] = []
    tech, where = vector_tech(platform)
    first = searches[0] if searches else {}
    extra = len(searches) - 1
    steps.append(
        step(
            "scope",
            "Pick the documents",
            "Metadata filter (owner + selected documents)",
            "Only your own ready documents (or the ones you selected) are searched.",
            details={
                "chunks_in_scope": first.get("searched_chunks") or first.get("corpus_chunks"),
                "vector_store": where,
            },
        )
    )
    steps.append(
        step(
            "vector_search",
            "Meaning search (vectors)",
            f"{cfg.EMBEDDING_MODEL} + {tech}",
            "The question is turned into a vector and compared with every chunk's vector; the "
            "closest in meaning come first, even when they use other words.",
            details={"candidates": cfg.POOL, "measure": "cosine similarity"},
            items=first.get("vector_top"),
        )
    )
    if first.get("bm25_top") is not None:
        steps.append(
            step(
                "bm25",
                "Keyword search (BM25)",
                "BM25Okapi (rank-bm25)",
                "Scores chunks by the exact words they share with the question, rare words "
                "counting more. Catches names, numbers and terms the vectors can miss.",
                details={"chunks_with_a_shared_word": first.get("bm25_matches"), "candidates": cfg.POOL},
                items=first.get("bm25_top"),
            )
        )
    if first.get("fused"):
        steps.append(
            step(
                "rrf",
                "Merge the lists (RRF)",
                f"Reciprocal Rank Fusion (k={cfg.RRF_K})",
                "Each list gives a chunk 1 / (60 + its rank); the scores are added. Uses only "
                "positions, so vector and keyword scores never need to be compared.",
                details={"lists_merged": first.get("lists")},
                items=first.get("rrf_top"),
            )
        )
    if first.get("rerank_top") is not None:
        # The final cut-off is RERANK_MIN (corrective retrieval searches with 0 and applies it
        # at the end), so "passed" is judged against it
        threshold = cfg.RERANK_MIN
        ranked = [{**c, "passed": c.get("score", 0) >= threshold} for c in first["rerank_top"]]
        passed = sum(1 for c in ranked if c["passed"])
        steps.append(
            step(
                "rerank",
                "Re-score with a cross-encoder",
                f"{cfg.RERANKER_MODEL} (local CPU)",
                "The reranker reads the question together with each of the top candidates and "
                "gives a relevance score. Chunks below the threshold are dropped; if none are "
                "left, the answer is 'I don't know'.",
                ms=found.get("stats", {}).get("rerank_ms"),
                details={
                    "candidates_read": first.get("reranked"),
                    "threshold": threshold,
                    "top_shown_passing": f"{passed} of {len(ranked)}",
                },
                items=ranked,
            )
        )
    chunks = found.get("chunks") or []
    steps.append(
        step(
            "context",
            "Passages for the model" + (" (parents)" if first.get("parents") else ""),
            "Parent-child expansion" if first.get("parents") else "Top chunks",
            "The best matches are kept (top k). With parent-child, each matched child is "
            "replaced by its larger parent, so the model reads the full context around it.",
            status="done" if chunks else "failed",
            ms=found.get("stats", {}).get("retrieval_ms"),
            details={"kept": len(chunks), "k": cfg.TOP_K, "extra_searches": extra if extra > 0 else 0},
            items=[
                {
                    "source": c["source"],
                    "page": c["page"],
                    "section": c.get("section") or None,
                    "score": _round(c.get("rerank", c.get("score"))),
                }
                for c in chunks
            ],
        )
    )
    for t in found.get("trace") or []:
        if t.get("step") in OPTIONAL_STEPS:
            title, what = OPTIONAL_STEPS[t["step"]]
            steps.append(
                step(
                    t["step"],
                    title,
                    "Pipeline option",
                    what,
                    details={k: v for k, v in t.items() if k not in ("step", "trace")},
                )
            )
    return steps


def answer_refused() -> dict:
    return step(
        "refused",
        "No passage relevant enough",
        "Refusal rule",
        f"No passage scored above the reranker threshold ({cfg.RERANK_MIN}), so the model is not "
        "asked at all: the answer is 'I don't know' instead of a guess.",
        status="done",
    )


def answer_prompt(prompt: str, chunks: int, compressed: bool) -> dict:
    return step(
        "prompt",
        "Build the prompt",
        "Prompt template (grounded answer + citation rules)",
        "The question and the passages, each labelled with its file and page, plus the rule: "
        "answer only from these passages and cite them as [file, p. N].",
        details={"passages": chunks, "words": len(prompt.split()), "compressed": compressed},
    )


def answer_llm(model: str, ms: float, first_token_ms: float | None, tokens: dict, status: str = "done") -> dict:
    return step(
        "llm",
        "Generate the answer",
        f"{model} via Ollama (local)",
        "The local model writes the answer token by token (streamed to the screen as a draft).",
        status=status,
        ms=ms,
        details={
            "first_token_ms": first_token_ms,
            "input_tokens": tokens.get("input"),
            "output_tokens": tokens.get("output"),
            "temperature": cfg.LLM_TEMPERATURE,
            "context_window": cfg.LLM_NUM_CTX,
        },
    )


def answer_verify(verified: dict, ms: float) -> dict:
    v = verified["verification"]
    kept = len(v.get("cited_pages") or [])
    return step(
        "verify",
        "Check the citations",
        "Citation checker (rule-based) + quote matching",
        "Every [file, p. N] in the draft must point to a page that was actually retrieved; "
        "others are removed. Each source then gets the sentence that best supports the answer.",
        ms=ms,
        details={
            "cited_pages_kept": kept,
            "citations_removed": v.get("removed_citations"),
            "answer_has_citations": verified["cited"],
            "sources_shown": len(verified.get("sources") or []),
        },
    )


def confidence(chunks: list[dict], verified: dict | None) -> dict:
    """A per-answer confidence SIGNAL from what was measured for this answer (reranker scores
    and citations). A rule, not a measured accuracy; the rule is shown with it."""
    scores = [float(c["rerank"]) for c in chunks if "rerank" in c]
    top = max(scores) if scores else None
    threshold = cfg.RERANK_MIN
    removed = (verified or {}).get("verification", {}).get("removed_citations") or 0
    cited = bool((verified or {}).get("cited"))
    if top is None:
        level = "unknown"
    elif top >= 0.5 and cited and removed == 0:
        level = "high"
    elif top >= threshold * 2 and (cited or removed == 0):
        level = "medium"
    else:
        level = "low"
    return {
        "level": level,
        "top_rerank": _round(top),
        "mean_rerank": _round(sum(scores) / len(scores)) if scores else None,
        "threshold": threshold,
        "passages_above_threshold": sum(1 for s in scores if s >= threshold),
        "passages": len(chunks),
        "cited": cited,
        "citations_removed": removed,
        "rule": "high: best reranker score >= 0.5, answer cites pages, no citation removed; "
        f"medium: best score >= {threshold * 2:g} and (cites pages or nothing removed); "
        "low: otherwise. A heuristic signal, not a measured accuracy.",
    }
