# Shared helpers for the Phase 3 evaluations: corpus and gold pages, metrics, and an
# LLM cache that keeps reruns identical while still counting calls and their time.
#
# LLM accounting: every rewrite/split call goes through `CachedLLM`. A cached reply
# costs nothing to replay, so its ORIGINAL generation time is added to the latency
# instead (taken from the cache). Latency = measured wall time - live LLM time + the
# LLM time of every call (live or cached). So numbers stay comparable between runs.

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.generation.llm as llm  # noqa: E402
from evaluation.evaluate import CORPUS, QUESTIONS, REWRITE_CACHE, find_gold, load_pages  # noqa: E402

LLM_CACHE = ROOT / "evaluation/llm_cache.json"


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def first_hit(chunks: list[dict], gold: set) -> int | None:
    for rank, chunk in enumerate(chunks, start=1):
        if (chunk["source"], chunk["page"]) in gold:
            return rank
    return None


def pdfs() -> list[Path]:
    found = sorted(CORPUS.glob("*.pdf"))
    if not found:
        sys.exit("No PDFs in data/raw/eval. Run: python -X utf8 evaluation/download_corpus.py")
    return found


def build_pipeline(**flags):
    from src.pipeline.rag_pipeline import RAGPipeline
    pipeline = RAGPipeline(**flags)
    for pdf in pdfs():
        pipeline.add_pdf(str(pdf))
    return pipeline


def main_questions() -> tuple[list[dict], dict]:
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    gold, problems = find_gold(questions, load_pages())
    if problems:
        sys.exit("Fix the questions first: python -X utf8 evaluation/evaluate.py --check")
    return questions, gold


# Validation / held-out split: every other question of each type, so both halves have
# the same mix of exact, semantic and unanswerable questions
def split(questions: list[dict]) -> tuple[list[dict], list[dict]]:
    validation, held_out = [], []
    for kind in ("exact", "semantic", "unanswerable"):
        group = [q for q in questions if q["type"] == kind]
        validation += group[0::2]
        held_out += group[1::2]
    return validation, held_out


class CachedLLM:
    """Replaces `generate` in the agent modules while active.

    - multi-query and HyDE rewrites of a question that the Phase 2 evaluation already
      made are taken from evaluation/rewrite_cache.json (same model), with their time;
    - every other prompt is answered by the real model once and stored in
      evaluation/llm_cache.json.
    """

    def __init__(self):
        self.prompts = json.loads(LLM_CACHE.read_text(encoding="utf-8")) if LLM_CACHE.exists() else {}
        self.rewrites = json.loads(REWRITE_CACHE.read_text(encoding="utf-8")) if REWRITE_CACHE.exists() else {}
        self.llm_ms = 0.0      # LLM time of all calls (cached: the recorded time)
        self.live_ms = 0.0     # time of calls actually made now (part of the wall time)
        self.live_calls = 0
        self._undo = []

    def generate(self, prompt: str) -> str:
        key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if key in self.prompts:
            llm.calls += 1
            entry = self.prompts[key]
        else:
            start = time.perf_counter()
            reply = self._real(prompt)                       # counts the call itself
            ms = 1000 * (time.perf_counter() - start)
            self.live_ms += ms
            self.live_calls += 1
            entry = self.prompts[key] = {"reply": reply, "ms": round(ms, 1)}
            LLM_CACHE.write_text(json.dumps(self.prompts, indent=1, ensure_ascii=False), encoding="utf-8")
        self.llm_ms += entry["ms"]
        return entry["reply"]

    def _cached_rewrite(self, kind: str, fallback):
        def rewrite(question: str):
            entry = self.rewrites.get(question, {})
            if kind in entry:
                llm.calls += 1
                self.llm_ms += entry[f"{kind}_ms"]
                return entry[kind]
            return fallback(question)
        return rewrite

    def __enter__(self):
        import src.agent.corrective as corrective
        import src.agent.decompose as decompose
        import src.agent.memory as memory
        import src.retrieval.query_rewriter as rewriter
        self._real = llm.generate
        for module in (decompose, memory, rewriter):
            self._undo.append((module, "generate", module.generate))
            module.generate = self.generate
        for name in ("multi_query", "hyde"):
            self._undo.append((corrective, name, getattr(corrective, name)))
            setattr(corrective, name, self._cached_rewrite("multi" if name == "multi_query" else "hyde",
                                                           getattr(rewriter, name)))
        return self

    def __exit__(self, *exc):
        for module, name, value in reversed(self._undo):
            setattr(module, name, value)
        self._undo.clear()
        return False


# Runs pipeline.retrieve_context and returns (result, latency_ms, llm_calls)
def timed_retrieve(pipeline, cache: CachedLLM, question: str, k: int = 3, sources=None, history=None):
    calls, llm_ms, live_ms = llm.calls, cache.llm_ms, cache.live_ms
    start = time.perf_counter()
    result = pipeline.retrieve_context(question, k, sources, history)
    wall = 1000 * (time.perf_counter() - start)
    latency = wall - (cache.live_ms - live_ms) + (cache.llm_ms - llm_ms)
    return result, latency, llm.calls - calls
