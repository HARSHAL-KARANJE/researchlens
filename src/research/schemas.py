# The records research mode works with, validated by Pydantic.
#
# Two layers:
#   Raw*  what an extractor returns for ONE chunk: names as written, a supporting quote.
#         A field the text does not state stays None (never a guess).
#   Fact  what is stored after validation: the quote resolved against the original chunk
#         (Evidence: document id + version, page span, chunk id, exact quote).
#
# IDs are stable hashes, so the same fact from a re-run gets the same id (repeatable writes).

import hashlib
import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ENTITY_TYPES = ("MODEL", "METHOD", "DATASET", "TASK", "METRIC", "ORGANIZATION")

# Relation types an extractor may return, and the entity types allowed at each end.
# "PAPER" is the document itself. EXTENDS is architectural ("Leaf+ extends Leaf");
# a measured improvement is never extracted as a relation: it is computed from two
# comparable experiments (compare.py), so it always rests on numbers.
RELATION_TYPES = {
    "PROPOSES": ({"PAPER"}, {"MODEL", "METHOD", "DATASET"}),
    "EXTENDS": ({"MODEL", "METHOD"}, {"MODEL", "METHOD"}),
    "VARIANT_OF": ({"MODEL", "METHOD"}, {"MODEL", "METHOD"}),
    "USES": ({"MODEL", "METHOD"}, {"MODEL", "METHOD", "DATASET"}),
    "EVALUATED_ON": ({"MODEL", "METHOD"}, {"DATASET", "TASK"}),
}
# Created from experiments, not extracted: model -[HAS_RESULT]-> experiment
DERIVED_RELATIONS = ("HAS_RESULT",)


def short_hash(*parts) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


# "Leaf+" -> "leafplus", "Leaf Plus" -> "leafplus", "Leaf++" -> "leafplusplus", "BERT-Base" -> "bertbase"
def normalize_name(name: str) -> str:
    text = unicodedata.normalize("NFKC", name).lower()
    text = text.replace("+", " plus ")
    return re.sub(r"[^a-z0-9]+", "", text)


# --- what an extractor returns for one chunk ---

class RawEntity(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    type: Literal["MODEL", "METHOD", "DATASET", "TASK", "METRIC", "ORGANIZATION"]
    quote: str = Field(min_length=3, max_length=400)


class RawExperiment(BaseModel):
    model: str = Field(min_length=1, max_length=80)
    model_version: str | None = None
    dataset: str | None = None
    dataset_version: str | None = None
    language: str | None = None
    split: str | None = None
    task: str | None = None
    conditions: str | None = None
    metric: str = Field(min_length=1, max_length=40)
    value: float
    unit: str | None = None
    # The text reports someone else's result ("Paper B reports 89% ..."): who
    attributed_to: str | None = None
    quote: str = Field(min_length=3, max_length=400)

    @field_validator("model_version", "dataset", "dataset_version", "language", "split", "task",
                     "conditions", "unit", "attributed_to", mode="before")
    @classmethod
    def blank_is_none(cls, value):
        # "", "null", "N/A", "unknown" mean the paper did not say: keep it absent
        if value is None:
            return None
        text = str(value).strip()
        return None if text.lower() in ("", "null", "none", "n/a", "na", "unknown", "-") else text


class RawRelation(BaseModel):
    type: Literal["PROPOSES", "EXTENDS", "VARIANT_OF", "USES", "EVALUATED_ON"]
    head: str = Field(min_length=1, max_length=80)   # "PAPER" for PROPOSES
    tail: str = Field(min_length=1, max_length=80)
    quote: str = Field(min_length=3, max_length=400)


class RawAlias(BaseModel):
    name: str = Field(min_length=1, max_length=80)    # the canonical name, e.g. "Leaf+"
    alias: str = Field(min_length=1, max_length=80)   # what this paper calls it, e.g. "Leaf Plus"
    quote: str = Field(min_length=3, max_length=400)


class RawStatement(BaseModel):
    text: str = Field(min_length=3, max_length=400)
    quote: str = Field(min_length=3, max_length=400)


class RawExtraction(BaseModel):
    entities: list[RawEntity] = []
    experiments: list[RawExperiment] = []
    relations: list[RawRelation] = []
    aliases: list[RawAlias] = []
    claims: list[RawStatement] = []
    limitations: list[RawStatement] = []
    future_work: list[RawStatement] = []


# --- stored facts ---

class Evidence(BaseModel):
    doc_id: str
    version_id: str
    source: str          # file name, for citations
    page_start: int
    page_end: int
    chunk_id: str
    quote: str           # exactly as it appears in the chunk


class Fact(BaseModel):
    """One extracted fact of one document, with the evidence it rests on."""
    fact_id: str
    kind: Literal["entity", "experiment", "relation", "alias", "claim", "limitation", "future_work"]
    doc_id: str
    data: dict
    evidence: Evidence


class Extraction(BaseModel):
    """Result of extracting one chunk: facts that passed validation, or a failure state."""
    chunk_id: str
    status: Literal["ok", "failed"]
    attempts: int
    error: str | None = None
    facts: list[Fact] = []
    rejected: list[dict] = []   # items dropped by validation, with the reason
    # The extractor's raw output (LLM JSON), so a change in validation can rebuild the facts
    # without asking the model again
    raw: dict | None = None
    validation_version: str | None = None


JSON_SCHEMA = RawExtraction.model_json_schema()
