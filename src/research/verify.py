# Verification of claims against their cited sources, behind one interface.
#
# There is no grounding / NLI model in this repository (Phase 4 here was multimodal
# ingestion), so the checks are what can be decided in Python:
#
#   source     the cited document is in scope, the cited chunk exists in the index, and the
#              cited page is that chunk's page
#   quotation  the cited quote really occurs in that chunk (documents.locate)
#   numbers    every number in the claim occurs in a cited quote, or is one of the claim's
#              declared derived numbers (computed in compare.py from cited numbers)
#   entities   the model names in the claim occur in a cited quote (or an alias of them does)
#
# Result labels:
#   supported    all checks pass
#   unsupported  a check fails (the failing check is named)
#   unverified   the checks pass but cannot decide it: a claim with no number and no entity,
#                whose meaning would need a grounding model. A valid page alone never makes
#                a claim "supported"
#
# A grounding model can be added as another Verifier with the same verify() signature.

import re

from src.research.documents import locate

NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?")


def numbers_in(text: str) -> set[float]:
    return {round(float(n), 4) for n in NUMBER.findall(text)}


class CheckVerifier:
    name = "source+quote+number checks"
    semantic = False   # does not judge meaning

    def __init__(self, chunk_map: dict, scope: set[str], resolution=None):
        self.chunks = chunk_map      # chunk id -> passage
        self.scope = scope           # doc ids in scope
        self.resolution = resolution

    def verify(self, claim: dict) -> dict:
        """claim: {"text", "citations": [{"doc_id", "chunk_id", "page", "quote"}],
                   "derived": [numbers computed from the cited ones], "entities": [names]}"""
        checks = []
        cites = claim.get("citations") or []
        if not cites:
            return {"status": "unsupported", "checks": [{"check": "source", "ok": False, "why": "no citation"}]}
        quotes = []
        for c in cites:
            unit = self.chunks.get(c.get("chunk_id"))
            if c.get("doc_id") not in self.scope:
                checks.append({"check": "source", "ok": False, "why": f"{c.get('doc_id')} is outside the selected documents"})
                continue
            if unit is None:
                checks.append({"check": "source", "ok": False, "why": "cited passage is not in the index (stale?)"})
                continue
            if unit["page"] != c.get("page"):
                checks.append({"check": "source", "ok": False,
                               "why": f"cited page {c.get('page')}, but the passage is on page {unit['page']}"})
                continue
            found = locate(c.get("quote", ""), unit["text"])
            checks.append({"check": "quotation", "ok": found is not None,
                           **({} if found else {"why": "quote not in the cited passage"})})
            if found:
                quotes.append(found)
        if not quotes or not all(ch["ok"] for ch in checks):
            return {"status": "unsupported", "checks": checks}

        joined = " ".join(quotes)
        derived = {round(float(x), 4) for x in claim.get("derived") or []}
        missing = numbers_in(claim["text"]) - numbers_in(joined) - derived
        # Page numbers and years in a citation marker are not claims
        missing -= {float(c.get("page")) for c in cites if c.get("page") is not None}
        checks.append({"check": "numbers", "ok": not missing,
                       **({"why": f"not in the cited quotes: {sorted(missing)}"} if missing else {})})
        names = claim.get("entities") or []
        absent = [n for n in names if not self._named(n, joined)]
        checks.append({"check": "entities", "ok": not absent,
                       **({"why": f"not named in the cited quotes: {absent}"} if absent else {})})
        if not all(ch["ok"] for ch in checks):
            return {"status": "unsupported", "checks": checks}
        decided = numbers_in(claim["text"]) or names
        return {"status": "supported" if decided else "unverified", "checks": checks,
                **({} if decided else {"why": "no number or entity to check; meaning not verified"})}

    def _named(self, name: str, text: str) -> bool:
        names = [name]
        if self.resolution and self.resolution.lookup(name):
            names = self.resolution.names_of(self.resolution.lookup(name))
        return any(locate(n, text) or n.lower() in text.lower() for n in names)
