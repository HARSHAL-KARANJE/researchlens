# FAISS vs Qdrant on the retrieval evaluation

Run 2026-12-24 on AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD (Windows 11), CPU only.
5 PDFs, 68 questions (53 answerable), default settings (parent-child + sections + hybrid + reranker), top 10 retrieved.
Search latency is per question (embedding + BM25 + vector search + reranking), in-process.

| Path | Recall@1 | Recall@3 | Recall@5 | MRR | Search p50 ms | Search p95 ms | Index s | Children |
|---|---|---|---|---|---|---|---|---|
| Phase 1-5 pipeline (reference) | 0.51 | 0.83 | 0.89 | 0.678 | 663 | 1012 | 46 | 573 |
| Phase 6 multi-user, FAISS | 0.51 | 0.83 | 0.89 | 0.678 | 682 | 1040 | 39 | 573 |
| Phase 6 multi-user, Qdrant | 0.51 | 0.83 | 0.89 | 0.678 | 700 | 970 | 42 | 573 |

Identical top-3 (source, page, text) as the reference: FAISS 68/68, Qdrant 68/68 questions.

Index time for the Phase 6 rows includes the upload (hashing, object storage, database rows).
Qdrant here is the embedded (in-process) mode with exact search; a Qdrant server adds a
network hop per search and was not measured (no Docker on the test machine).
