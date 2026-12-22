# Answer evaluation

Run on 2026-12-22. Full pipeline (hybrid search + reranker, k=3) with `llama3.2:3b`
on 5 papers: 53 answerable and 15 unanswerable questions.

- **Answered (coverage)**: answerable questions that got an answer instead of "I don't know".
  This is NOT correctness: an answer can be given and still be wrong
- **Correct**: the answer contains the expected key fact (e.g. "8" heads, "28.4" BLEU), out of all
  answerable questions; **Correct when answered** divides by the answered ones only
- **Cites a real page**: the model itself cited a page it was given (citation validity)
- **Cites the evidence page**: a cited page contains the question's evidence phrase
- **Has an invented number**: a number in the answer appears neither in the question nor in
  the text the LLM was given (a simple, objective hallucination check)
- **Refusal accuracy**: answerable answered + unanswerable refused, over all questions
- **Mean s / P95 s**: seconds per question including the LLM, over all questions

Not measured: answer *relevance* and *claim-level* support. They need human labels or a
judge model, which this set does not have; key-fact matching is the only correctness signal.

| Setup | Answered (coverage) | Correct | Correct when answered | Cites a real page | Cites the evidence page | Has an invented number | Unanswerable refused | Refusal accuracy | Words to LLM | Mean s | P95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Parent-child + sections | 85% | 70% | 82% | 38% | 23% | 9% | 100% | 88% | 644 | 13.1 | 24.7 |
| Parent-child + sections + compression | 77% | 64% | 83% | 51% | 30% | 8% | 100% | 82% | 288 | 9.4 | 17.1 |
| Fixed chunks | 77% | 68% | 88% | 30% | 19% | 6% | 100% | 82% | 473 | 10.7 | 19.4 |

Caveats: key-fact matching is lenient (it checks one term, not the whole answer), the LLM
is a small local model with some randomness, and each question is about 2%.
Every answer is in evaluation/answer_details.json.
