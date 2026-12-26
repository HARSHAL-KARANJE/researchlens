# Entity resolution: which names in which papers mean the same thing.
#
#   1. Normalized names: "Leaf+", "Leaf Plus" and "LEAF+" all normalize to "leafplus"
#      (schemas.normalize_name), so they are one entity
#   2. Contextual evidence: an alias fact ('"Leaf Plus" refers to Leaf+', with its quote)
#      joins two names even when they normalize differently
#   3. Everything else stays apart. Similar names WITHOUT such evidence ("Leaf+" and
#      "Leaf++") are listed as unresolved, never merged. Names connected by EXTENDS or
#      VARIANT_OF are known to be different entities ("Leaf" and "Leaf+")
#
# Original spellings and the documents using them are kept on every entity.
# Resolution runs over the facts of the documents in scope only, so an alias stated
# only in an excluded paper does not join anything.

import difflib
from collections import Counter, defaultdict

from src.research.schemas import normalize_name

SIMILAR = 0.8   # name similarity at which two unconnected names are reported as unresolved


class Resolution:
    def __init__(self, facts: list):
        self._parent = {}
        mentions = defaultdict(list)          # key -> [(name as written, doc_id)]
        types = defaultdict(Counter)          # key -> entity type votes
        proposed = set()                      # keys a paper says it introduces
        distinct = set()                      # pairs of keys known to be different

        def mention(name, kind, doc):
            key = normalize_name(name)
            if not key:
                return None
            mentions[key].append((name, doc))
            if kind:
                types[key][kind] += 1
            self._parent.setdefault(key, key)
            return key

        for f in facts:
            d = f.data
            if f.kind == "entity":
                mention(d["name"], d["type"], f.doc_id)
            elif f.kind == "experiment":
                mention(d["model"], "MODEL", f.doc_id)
                if d.get("dataset"):
                    mention(d["dataset"], "DATASET", f.doc_id)
            elif f.kind == "relation":
                tail = mention(d["tail"], None, f.doc_id)
                if d["head"] == "PAPER":
                    proposed.add(tail)
                else:
                    head = mention(d["head"], None, f.doc_id)
                    if d["type"] in ("EXTENDS", "VARIANT_OF"):
                        distinct.add(frozenset((head, tail)))

        self.alias_evidence = []
        for f in facts:
            if f.kind == "alias":
                a = mention(f.data["alias"], None, f.doc_id)
                b = mention(f.data["name"], None, f.doc_id)
                if a and b and frozenset((a, b)) not in distinct:
                    self._union(b, a, prefer=b)
                    self.alias_evidence.append(f)

        # Group keys by their root
        groups = defaultdict(list)
        for key in self._parent:
            groups[self._find(key)].append(key)

        self.entities = {}        # entity_id -> {...}
        self._by_key = {}
        for root, keys in groups.items():
            votes = Counter()
            for k in keys:
                votes.update(types[k])
            kind = votes.most_common(1)[0][0] if votes else "MODEL"
            # The canonical key: the name a paper introduces, else the root
            canonical = next((k for k in keys if k in proposed), root)
            written = Counter(name for k in keys for name, _ in mentions[k])
            # Display: the spelling used for the canonical key most often
            display = Counter(name for name, _ in mentions[canonical]).most_common(1)[0][0]
            eid = f"ent:{kind.lower()}:{canonical}"
            self.entities[eid] = {
                "entity_id": eid,
                "name": display,
                "type": kind,
                "keys": sorted(keys),
                "names": sorted(written),
                "documents": sorted({doc for k in keys for _, doc in mentions[k]}),
                "mentions": [{"name": n, "doc_id": doc} for k in keys for n, doc in mentions[k]],
            }
            for k in keys:
                self._by_key[k] = eid

        # Similar names with no evidence either way: reported, not merged
        self.unresolved = []
        ids = list(self.entities)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                ea, eb = self.entities[a], self.entities[b]
                if ea["type"] != eb["type"]:
                    continue
                if any(frozenset((x, y)) in distinct for x in ea["keys"] for y in eb["keys"]):
                    continue
                score = max(difflib.SequenceMatcher(None, x, y).ratio() for x in ea["keys"] for y in eb["keys"])
                if score >= SIMILAR:
                    self.unresolved.append({
                        "entities": [a, b], "names": [ea["name"], eb["name"]], "similarity": round(score, 2),
                        "reason": "similar names, but no evidence that they are the same entity",
                    })

    def _find(self, key):
        while self._parent[key] != key:
            self._parent[key] = self._parent[self._parent[key]]
            key = self._parent[key]
        return key

    def _union(self, a, b, prefer):
        ra, rb = self._find(a), self._find(b)
        if ra != rb:
            keep = self._find(prefer)
            other = rb if keep == ra else ra
            self._parent[other] = keep

    # Entity id for a name as written, or None
    def lookup(self, name: str) -> str | None:
        return self._by_key.get(normalize_name(name))

    def same(self, a: str, b: str) -> bool:
        ea, eb = self.lookup(a), self.lookup(b)
        return ea is not None and ea == eb

    def names_of(self, entity_id: str) -> list[str]:
        return self.entities[entity_id]["names"] if entity_id in self.entities else []

    # Entities whose name (or alias) occurs in a text, longest first: "Leaf+" before "Leaf"
    def find_in(self, text: str, ordered: bool = False) -> list[str]:
        import re
        found, taken, first = [], [], {}
        candidates = sorted(
            ((name, eid) for eid, e in self.entities.items() for name in e["names"]),
            key=lambda x: -len(x[0]),
        )
        for name, eid in candidates:
            pattern = r"(?<![\w+])" + re.escape(name) + r"(?![\w+])"
            for m in re.finditer(pattern, text, re.IGNORECASE):
                if any(m.start() < e and s < m.end() for s, e in taken):
                    continue
                taken.append((m.start(), m.end()))
                first[eid] = min(first.get(eid, m.start()), m.start())
                if eid not in found:
                    found.append(eid)
        # ordered: in the order they appear in the text
        return sorted(found, key=first.get) if ordered else found
