# Conversation memory: lets the user ask follow-up questions.
#
#   "What optimizer does the Transformer use?"   -> Adam
#   "What about its dropout rate?"               -> "its" means nothing to a search
#
# The memory does ONE thing: it rewrites a follow-up into a question that stands on its
# own ("What is the Transformer's dropout rate?"). That question then goes through the
# normal pipeline. The retriever and the reranker never see the chat history, so old
# answers can't pose as evidence, and the refusal rule is unchanged.
#
# The pipeline stays stateless (one shared pipeline serves every user). The history is
# kept here, per session, IN THE SERVER PROCESS: it is lost on restart and is not shared
# between server processes. One session can only read its own turns.

import re
from collections import OrderedDict, deque

from config.settings import MEMORY_ANSWER_CHARS, MEMORY_MAX_SESSIONS, MEMORY_MAX_TURNS, MEMORY_USE_TURNS
from src.generation.llm import generate

MAX_TURNS = MEMORY_MAX_TURNS
USE_TURNS = MEMORY_USE_TURNS
MAX_SESSIONS = MEMORY_MAX_SESSIONS

# Words that point back at something said earlier
REFERENCE = re.compile(
    r"\b(it|its|they|them|their|theirs|this|that|these|those|he|she|his|her|"
    r"the same|former|latter|also|else|again|more)\b"
    r"|^\s*(and|but|so|what about|how about)\b",
    re.IGNORECASE,
)

# A question this short can hardly stand on its own
SHORT_WORDS = 5

# "[bert.pdf, page 4]" is noise in a chat history
CITATION = re.compile(r"\s*\[[^\[\]]*page\s*\d+\]", re.IGNORECASE)

# Reply lines that are the model talking, not the question
CHATTER = re.compile(r"^(here|sure|the (standalone|rewritten) question|rewritten|standalone question)\b[^?]*:?\s*$", re.IGNORECASE)

PROMPT = """Rewrite the last question so that it can be understood without the conversation. Replace words like "it", "that" or "they" with what they refer to.
If the question already makes sense on its own, write it again unchanged.
Write only the question, nothing else.

Conversation:
{conversation}

Last question: {question}
Standalone question:"""


# Could this question depend on what was said before?
def looks_like_follow_up(question: str) -> bool:
    return bool(REFERENCE.search(question)) or len(question.split()) <= SHORT_WORDS


# The question in the model's reply: the first line that is not chatter, preferring
# one that ends with "?"; "" if there is none
def parse_reply(reply: str) -> str:
    lines = []
    for line in reply.splitlines():
        line = re.sub(r"^(standalone question|rewritten question)\s*:\s*", "", line.strip(), flags=re.IGNORECASE)
        line = line.strip(' "\'')
        if line and not CHATTER.match(line):
            lines.append(line)
    questions = [line for line in lines if line.endswith("?")]
    return (questions or lines or [""])[0]


# history: [(question, answer), ...], oldest first
# Returns (the question to search with, LLM calls made): rewritten if it is a
# follow-up, else unchanged
def rewrite_follow_up(question: str, history: list[tuple[str, str]] | None) -> tuple[str, int]:
    if not history or not looks_like_follow_up(question):
        return question, 0

    conversation = "\n".join(f"User: {q}\nAssistant: {a[:300]}" for q, a in history[-USE_TURNS:])
    try:
        reply = generate(PROMPT.format(conversation=conversation, question=question))
    except RuntimeError:
        # LLM unavailable: search with the question as asked
        return question, 1

    rewritten = parse_reply(reply)
    # A rambling or empty reply is not a question: keep the original
    if not 5 <= len(rewritten) <= 300:
        return question, 1
    return rewritten, 1


# Kept for callers that only want the question
def standalone_question(question: str, history: list[tuple[str, str]] | None) -> str:
    return rewrite_follow_up(question, history)[0]


# The chat history of many users, kept in this process's memory
class Sessions:
    def __init__(self, max_sessions: int = MAX_SESSIONS, max_turns: int = MAX_TURNS):
        self.max_sessions = max_sessions
        self.max_turns = max_turns
        self._turns: OrderedDict[str, deque] = OrderedDict()

    # The session's turns, oldest first (empty for a new session). A copy: changing it
    # doesn't change the session
    def history(self, session_id: str) -> list[tuple[str, str]]:
        return list(self._turns.get(session_id, []))

    def add(self, session_id: str, question: str, answer: str) -> None:
        turns = self._turns.setdefault(session_id, deque(maxlen=self.max_turns))
        turns.append((question, CITATION.sub("", answer).strip()[:MEMORY_ANSWER_CHARS]))
        # Most recently used last; drop the oldest session when full
        self._turns.move_to_end(session_id)
        while len(self._turns) > self.max_sessions:
            self._turns.popitem(last=False)

    # Returns True if there was a session to clear
    def clear(self, session_id: str) -> bool:
        return self._turns.pop(session_id, None) is not None

    def __len__(self) -> int:
        return len(self._turns)


# Quick test (needs Ollama running)
if __name__ == "__main__":
    history = [("Which optimizer was used to train the Transformer?", "The Transformer was trained with the Adam optimizer.")]
    for q in ["What about its dropout rate?", "How many attention heads does the Transformer have?"]:
        print(f"{q!r} -> {standalone_question(q, history)!r}")
