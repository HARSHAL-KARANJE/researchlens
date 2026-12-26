# Phase 4 evaluation: multimodal ingestion

Run on 2026-12-24. Corpus: the 5 arXiv papers of data/raw/eval. Default pipeline (hybrid + reranker + parent-child + sections, cut-off 0.12), k = 3, real models.
Questions: 23 whose answer is a table cell and 6 about a figure (evaluation/questions_multimodal.json), plus the 68 main questions to check that nothing else gets worse.
Sample sizes are small: one table question is about 4 points, one figure question about 17.

## A. Where the answers are

| Questions | Key fact on the page | Table / figure detected | Key fact in the extracted item | Also in the ordinary text |
|---|---|---|---|---|
| table (23) | 23/23 | 23/23 | 23/23 | 1/23 |
| figure (6) | 6/6 | 6/6 | 5/6 | 6/6 |

Not in the extracted item: ['fig-1'].

## B. Retrieval

Recall@3: the evidence page is among the 3 chunks sent to the LLM. Item retrieved: the table or figure chunk itself is among them.

| Configuration | Index s | Chunks | Tables: Recall@3 | Tables: item retrieved | Figures: Recall@3 | Figures: item retrieved | Main 68: Recall@3 | Main: MRR | Main: answered | Main: refused | Mean ms | P95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Phase 3 default (text only) | 43 | 573 | 0.96 | 0% | 0.83 | 0% | 0.74 | 0.60 | 94% | 87% | 725 | 1023 |
| + tables | 71 | 616 | 0.96 | 83% | 0.83 | 0% | 0.74 | 0.60 | 94% | 87% | 702 | 904 |
| + figures (text layer only) | 37 | 595 | 0.96 | 0% | 0.83 | 67% | 0.72 | 0.59 | 94% | 87% | 695 | 976 |
| + figures with OCR of figure images | 58 | 596 | 0.96 | 0% | 0.83 | 67% | 0.72 | 0.59 | 94% | 87% | 765 | 1183 |
| + tables + OCR | 64 | 616 | 0.96 | 83% | 0.83 | 0% | 0.74 | 0.60 | 94% | 87% | 731 | 960 |
| + tables + figures + OCR | 69 | 639 | 0.96 | 83% | 0.83 | 67% | 0.74 | 0.59 | 94% | 87% | 676 | 866 |

Change on the 68 main questions against the text-only default:

| Configuration | Recovered | Lost | Wrongly answered |
|---|---|---|---|
| + tables | 1 ['dpr-5'] | 1 ['sbert-6'] | 0  |
| + figures (text layer only) | 0  | 1 ['bert-4'] | 0  |
| + figures with OCR of figure images | 0  | 1 ['bert-4'] | 0  |
| + tables + OCR | 1 ['dpr-5'] | 1 ['sbert-6'] | 0  |
| + tables + figures + OCR | 1 ['dpr-5'] | 1 ['bert-4'] | 0  |

## C. Answers (llama3.2:3b)

Correct: the answer contains the key fact. Of the 68 main questions only those whose context Phase 4 changes are asked again (20 answerable, 1 unanswerable); every other one gets the identical prompt, so the identical answer.

| Configuration | Tables: answered | Tables: correct | Figures: answered | Figures: correct | Changed main: answered | Changed main: correct | Changed unanswerable: refused | Mean s (tables) |
|---|---|---|---|---|---|---|---|---|
| Phase 3 default (text only) | 57% | 35% | 83% | 50% | 100% | 95% | 100% | 16.9 |
| + tables + OCR | 83% | 57% | 67% | 33% | 100% | 85% | 100% | 11.1 |
| + tables + figures + OCR | 83% | 57% | 83% | 67% | 90% | 80% | 100% | 11.1 |

| Question | Phase 3 default (text only) | + tables + OCR | + tables + figures + OCR |
|---|---|---|---|
| tab-1 | refused | refused | refused |
| tab-2 | refused | wrong | wrong |
| tab-3 | refused | correct | correct |
| tab-4 | correct | correct | correct |
| tab-5 | wrong | wrong | wrong |
| tab-6 | wrong | correct | correct |
| tab-7 | wrong | correct | correct |
| tab-8 | refused | refused | refused |
| tab-9 | correct | wrong | wrong |
| tab-10 | refused | correct | correct |
| tab-11 | wrong | wrong | wrong |
| tab-12 | correct | correct | correct |
| tab-13 | correct | wrong | wrong |
| tab-14 | refused | refused | refused |
| tab-15 | refused | correct | correct |
| tab-16 | correct | correct | correct |
| tab-17 | refused | wrong | wrong |
| tab-18 | correct | correct | correct |
| tab-19 | refused | refused | refused |
| tab-20 | wrong | correct | correct |
| tab-21 | correct | correct | correct |
| tab-22 | correct | correct | correct |
| tab-23 | refused | correct | correct |
| fig-1 | correct | correct | correct |
| fig-2 | refused | refused | refused |
| fig-3 | wrong | wrong | wrong |
| fig-4 | correct | correct | correct |
| fig-5 | correct | wrong | correct |
| fig-6 | wrong | refused | correct |
| att-2 | correct | wrong | wrong |
| bert-1 | correct | correct | correct |
| bert-2 | correct | correct | correct |
| bert-4 | correct | correct | refused |
| bert-5 | correct | correct | correct |
| bert-8 | correct | correct | correct |
| rag-4 | correct | correct | correct |
| rag-5 | correct | correct | correct |
| dpr-1 | correct | correct | correct |
| dpr-2 | correct | correct | correct |
| dpr-4 | correct | correct | correct |
| dpr-5 | correct | correct | correct |
| dpr-6 | correct | correct | correct |
| dpr-8 | correct | correct | correct |
| sbert-3 | correct | correct | correct |
| sbert-4 | wrong | wrong | wrong |
| sbert-5 | correct | correct | correct |
| sbert-6 | correct | wrong | refused |
| sbert-8 | correct | correct | correct |
| sbert-10 | correct | correct | correct |
| none-12 | refused | refused | refused |

## D. OCR on scanned papers

attention.pdf, sbert.pdf rendered as image-only PDFs (200 dpi, grey, JPEG) in data/raw/eval_scanned; the other 3 papers stay text PDFs. 21 answerable questions are about the scanned papers; the 15 unanswerable questions are included.

- OCR word accuracy against the real text layer: mean 83%, worst page 31% (26 pages)
- OCR time: 9.9 s per page (CPU, RapidOCR)

| Index | Recall@3 | MRR | Answerable answered | Unanswerable refused | Index s | Files skipped |
|---|---|---|---|---|---|---|
| Text PDFs (upper bound) | 0.62 | 0.55 | 90% | 87% | 42 | - |
| Scans, OCR off | 0.00 | 0.00 | 43% | 87% | 23 | attention.pdf, sbert.pdf |
| Scans, OCR on | 0.57 | 0.52 | 90% | 87% | 230 | - |
