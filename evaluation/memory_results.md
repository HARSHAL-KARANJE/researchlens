# Memory evaluation

Run on 2026-12-22. 9 follow-up questions (one after two turns) and 3 standalone controls; default pipeline, k = 3. Memory is in-process (lost on restart), per session id.
Sample size: 9 + 3 cases, so one case is 11 / 33 percentage points: a check that the mechanism works.

| Search with | Recall@3 |
|---|---|
| The follow-up as typed | 0.56 |
| The memory rewrite | 1.00 |

- Follow-up resolution rate (the rewrite names the referent): 8/9
- LLM calls per follow-up: 1.00
- Extra latency of memory per follow-up: mean 2868 ms, P95 3235 ms
- Standalone controls preserved: 1/3 (unnecessary rewrites: 2; all 3 are short, so they DO reach the rewriter)

## Rewrites

| Id | As typed | Rewritten | Resolved | Found as typed | Found with memory |
|---|---|---|---|---|---|
| f-1 | What about its dropout rate? | What about the Transformer's dropout rate? | yes | yes | yes |
| f-2 | And how large is its vocabulary? | How large is BERT's vocabulary? | yes | no | yes |
| f-3 | How long does it take to build that index? | How long does FAISS take to build? | yes | yes | yes |
| f-4 | How many parameters does it have? | How many parameters does BART-large have? | yes | no | yes |
| f-5 | What GLUE score does it achieve? | What GLUE score does BERT-Large achieve? | yes | yes | yes |
| f-6 | How many identical layers are in its encoder? | How many identical layers are in its encoder? | no | yes | yes |
| f-7 | How many documents does it contain? | How many documents does RAG use as its external knowledge? | yes | no | yes |
| f-8 | Which FAISS index type does it use? | What FAISS index type does DPR use? | yes | no | yes |
| f-9 | How many documents are in that Wikipedia index? | How many documents are in RAG's external knowledge? | yes | yes | yes |

| Control | Rewritten | Preserved |
|---|---|---|
| What is BERT? | What is BERT? | yes |
| Define self-attention. | What is self-attention? | no |
| How does DPR work? | How does the DPR work? | no |
