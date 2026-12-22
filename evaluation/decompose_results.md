# Query decomposition evaluation

Run on 2026-12-22. 10 two-part questions (7 across two papers, 3 within one), default pipeline, k = 3; decomposed: up to 2 chunks per part, at most 4 in total.
Sample size: 10 questions, so one question = 10 percentage points. Treat this as a smoke test, not a benchmark.

| Decomposition | Part recall | All parts | Partial | Answer: both facts | Answer: one fact | Chunks / q | LLM calls / q (retrieval) | Mean ms | P95 ms |
|---|---|---|---|---|---|---|---|---|---|
| off | 55% | 20% | 70% | 60% | 20% | 2.90 | 0.00 | 597 | 645 |
| on | 75% | 60% | 30% | 60% | 30% | 3.70 | 1.00 | 4208 | 4549 |

Ordinary single-part questions (53): Recall@3 0.74 off, 0.74 on. False splits: 4.
- 'What does the model use as its external, non-parametric knowledge?' -> ['What does the model use as its external, non-parametric knowledge?', 'What does the model use as its external knowledge?', 'What does the model use as its non-parametric knowledge?']
- 'Which variant can draw on a different passage for each word it generates?' -> ['Which variant of BERT can draw on a different passage for each word it generates?', 'Can BERT draw on a different passage for each word it generates?']
- 'How is the closeness between a question and a passage computed?' -> ['How is the closeness between a question and a passage computed?', 'How is the closeness between a question and a passage measured?', 'How is the closeness between a question and a passage computed for the Transformer?']
- 'What networks encode the questions and the passages in DPR?' -> ['What networks encode the questions in DPR?', 'What networks encode the passages in DPR?']

## Splits

| Question | Parts |
|---|---|
| How many parameters does BERT-Large have, and how many does the BART generator in RAG have? | How many parameters does BERT-Large have? / How many parameters does the BART generator in RAG have? |
| Which library does DPR use to index passage embeddings, and what search technique does RAG use to find its top documents? | Which library does DPR use to index passage embeddings? / What search technique does RAG use to find its top documents? |
| What networks encode questions and passages in DPR, and which seq2seq model is the RAG generator? | What networks encode questions and passages in DPR? / Which seq2seq model is the RAG generator? |
| How many identical layers are in the Transformer encoder, and what is the hidden size of BERT-Base? | How many identical layers are in the Transformer encoder? / What is the hidden size of BERT-Base? |
| On what GPUs was the Transformer trained, and which optimizer did it use? | On what GPUs was the Transformer trained, and which optimizer did it use? |
| How long does BERT need to compare 10,000 sentences, and how many questions per second can DPR process? | How long does BERT need to compare 10,000 sentences? / How many questions per second can DPR process? |
| What percentage of tokens does BERT mask during pre-training, and what GLUE score does it achieve? | What percentage of tokens does BERT mask during pre-training? / What GLUE score does BERT achieve? |
| What dropout rate does the base Transformer use, and how many parallel attention heads does it have? | What dropout rate does the base Transformer use? / How many parallel attention heads does the base Transformer have? |
| Which corpora was BERT pre-trained on, and what does RAG use as its external knowledge? | Which corpora was BERT pre-trained on? / What does RAG use as its external knowledge? |
| How large is BERT's WordPiece vocabulary, and which hard negative passages give DPR the best results? | How large is BERT's WordPiece vocabulary? / Which hard negative passages give DPR the best results? |

## Answers

| Question | Off: facts | On: facts |
|---|---|---|
| m-1 | 2/2 | 2/2 |
| m-2 | 2/2 | 1/2 |
| m-3 | 2/2 | 1/2 |
| m-4 | 1/2 | 2/2 |
| m-5 | 0/2 | 0/2 |
| m-6 | 0/2 | 1/2 |
| m-7 | 2/2 | 2/2 |
| m-8 | 2/2 | 2/2 |
| m-9 | 2/2 | 2/2 |
| m-10 | 1/2 | 2/2 |
