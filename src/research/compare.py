# Comparisons, contradictions and gaps, computed in Python from the stored experiments.
# No number here comes from the language model.
#
#   matrix()          a pandas table, one row per reported result, with its citation
#   setting           the conditions that make two results comparable:
#                     task, metric, unit, dataset, dataset version, split, language, conditions
#   improvements()    a model vs the model it extends, per setting: percentage points and
#                     relative change; a missing baseline stays missing; a 0 baseline has
#                     no relative change (division by zero is reported, not hidden)
#   contradictions()  the SAME experiment reported with different values (e.g. a paper
#                     attributing 89% to B's experiment where B reports 91%), kept apart
#                     from DIFFERENT experiments (same model, other language or split),
#                     which are not contradictions; the differing fields are named
#   gaps()            limitations, future work, and comparisons the selected papers lack

import re

import pandas as pd

from src.research.schemas import normalize_name

SETTING = ["task", "metric", "unit", "dataset", "dataset_version", "split", "language", "conditions"]
COLUMNS = ["model", "model_as_written", "value", *SETTING, "attributed_to", "about_doc",
           "reported_by", "source", "page", "quote", "fact_id"]


# pandas stores a missing text value as NaN or None: both mean "not stated"
def _v(value):
    if value is None:
        return None
    try:
        return None if pd.isna(value) else value
    except (TypeError, ValueError):
        return value


def _norm(value):
    value = _v(value)
    if value is None:
        return None
    # "%" has no letters or digits: keep symbols that are the whole value
    return normalize_name(str(value)) or str(value).strip().lower() or None


def matrix(facts: list, resolution, docs: dict) -> pd.DataFrame:
    rows = []
    for f in facts:
        if f.kind != "experiment":
            continue
        d = f.data
        eid = resolution.lookup(d["model"])
        about = resolve_reference(d.get("attributed_to"), d["model"], facts, resolution, docs) \
            if d.get("attributed_to") else f.doc_id
        rows.append({
            "model": resolution.entities[eid]["name"] if eid else d["model"],
            "model_as_written": d["model"], "value": d["value"],
            **{k: d.get(k) for k in SETTING},
            "attributed_to": d.get("attributed_to"), "about_doc": about,
            "reported_by": f.doc_id, "source": f.evidence.source, "page": f.evidence.page_start,
            "quote": f.evidence.quote, "fact_id": f.fact_id,
        })
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.sort_values(["model", "language", "value"], na_position="last").reset_index(drop=True)


# "Paper B" / "Smith et al." -> the document meant: a title or file name that contains the
# reference, else the paper that proposes the model; None when it cannot be told
def resolve_reference(ref, model, facts, resolution, docs):
    if not ref:
        return None
    words = normalize_name(re.sub(r"\bet\s+al\.?", "", ref))
    for doc_id, entry in docs.items():
        if words and (words in normalize_name(entry.get("title", "")[:60]) or words in normalize_name(entry["source"])):
            return doc_id
    eid = resolution.lookup(model)
    for f in facts:
        if f.kind == "relation" and f.data["type"] == "PROPOSES" and resolution.lookup(f.data["tail"]) == eid:
            return f.doc_id
    return None


def setting_key(row) -> tuple:
    return tuple(_norm(row[k]) for k in SETTING)


def describe_setting(row) -> str:
    parts = [f"{k.replace('_', ' ')} {row[k]}" for k in SETTING if _v(row[k]) is not None]
    return ", ".join(parts) or "setting not stated"


def differing(a, b) -> list[str]:
    return [k for k in SETTING if _norm(a[k]) != _norm(b[k])]


def change(new: float, base: float, unit) -> dict:
    out = {"new": new, "baseline": base, "absolute": round(new - base, 4)}
    out["absolute_unit"] = "percentage points" if unit in ("%", "percent") else (unit or "units")
    if base == 0:
        out["relative_pct"] = None
        out["note"] = "baseline is 0: a relative change is undefined"
    else:
        out["relative_pct"] = round(100 * (new - base) / abs(base), 2)
    return out


# Baselines: what each model extends, in scope
def baselines(facts, resolution) -> dict:
    out = {}
    for f in facts:
        if f.kind == "relation" and f.data["type"] == "EXTENDS":
            a, b = resolution.lookup(f.data["head"]), resolution.lookup(f.data["tail"])
            if a and b and a != b:
                out.setdefault(a, []).append((b, f))
    return out


def improvements(df: pd.DataFrame, facts, resolution, model: str | None = None) -> list[dict]:
    own = df[[_v(x) is None for x in df["attributed_to"]]]   # each paper's own results, not what others say
    out = []
    for new_id, bases in baselines(facts, resolution).items():
        new_name = resolution.entities[new_id]["name"]
        if model and resolution.lookup(model) != new_id:
            continue
        for base_id, rel in bases:
            base_name = resolution.entities[base_id]["name"]
            new_rows = own[own["model"] == new_name]
            base_rows = own[own["model"] == base_name]
            for _, n in new_rows.iterrows():
                match = [b for _, b in base_rows.iterrows() if setting_key(b) == setting_key(n)]
                entry = {"model": new_name, "baseline": base_name, "setting": describe_setting(n),
                         "extends_evidence": {"source": rel.evidence.source, "page": rel.evidence.page_start,
                                              "quote": rel.evidence.quote},
                         "new": {"value": n["value"], "source": n["source"], "page": n["page"], "quote": n["quote"]}}
                if not match:
                    entry["status"] = "missing baseline"
                    entry["explanation"] = (f"No result for {base_name} in this setting ({describe_setting(n)}) "
                                            f"in the selected documents, so this result alone cannot show an improvement.")
                elif _norm(n["metric"]) is None or _norm(n["unit"]) is None:
                    entry["status"] = "incomparable"
                    entry["explanation"] = "metric or unit not stated, so the values cannot be compared"
                else:
                    b = match[0]
                    entry["status"] = "compared"
                    entry["baseline_result"] = {"value": b["value"], "source": b["source"], "page": b["page"],
                                                "quote": b["quote"]}
                    entry["change"] = change(float(n["value"]), float(b["value"]), _v(n["unit"]))
                out.append(entry)
    return out


def contradictions(df: pd.DataFrame) -> dict:
    conflicts, different = [], []
    rows = [r for _, r in df.iterrows()]
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if a["model"] != b["model"] or a["reported_by"] == b["reported_by"]:
                continue
            if setting_key(a) == setting_key(b):
                # Same experiment? Only when both talk about the same paper's run
                if a["about_doc"] and b["about_doc"] and a["about_doc"] != b["about_doc"]:
                    continue
                if abs(float(a["value"]) - float(b["value"])) > 1e-9:
                    own, other = (a, b) if _v(a["attributed_to"]) is None else (b, a)
                    conflicts.append({
                        "type": "conflicting report",
                        "model": a["model"], "setting": describe_setting(a),
                        "reports": [{"value": r["value"], "source": r["source"], "page": r["page"],
                                     "quote": r["quote"], "attributed_to": r["attributed_to"]} for r in (own, other)],
                        "explanation": (f"{other['source']} reports {other['value']} for the same experiment "
                                        f"({describe_setting(a)}) that {own['source']} reports as {own['value']}"
                                        + (f"; {other['source']} attributes it to {other['attributed_to']}"
                                           if _v(other["attributed_to"]) is not None else "") + "."),
                    })
            else:
                fields = differing(a, b)
                different.append({
                    "type": "different experiments",
                    "model": a["model"], "fields": fields,
                    "results": [{"value": r["value"], "setting": describe_setting(r), "source": r["source"],
                                 "page": r["page"]} for r in (a, b)],
                    "explanation": (f"{a['value']} ({a['source']}) and {b['value']} ({b['source']}) are not in conflict: "
                                    f"they differ in {', '.join(f.replace('_', ' ') for f in fields)}."),
                })
    return {"conflicts": conflicts, "different_experiments": different}


def gaps(df: pd.DataFrame, facts, resolution) -> list[dict]:
    out = []
    for f in facts:
        if f.kind in ("limitation", "future_work"):
            out.append({"type": f.kind.replace("_", " "), "text": f.data["text"],
                        "source": f.evidence.source, "page": f.evidence.page_start, "quote": f.evidence.quote})
    for entry in improvements(df, facts, resolution):
        if entry["status"] == "missing baseline":
            out.append({"type": "missing comparison", "text": entry["explanation"],
                        "source": entry["new"]["source"], "page": entry["new"]["page"], "quote": entry["new"]["quote"]})
    return out


def table_for_report(df: pd.DataFrame) -> list[list[str]]:
    head = ["Model", "Value", "Setting", "Reported by", "Cited"]
    rows = [head]
    for _, r in df.iterrows():
        who = r["source"] + (f" (attributes to {r['attributed_to']})" if _v(r["attributed_to"]) is not None else "")
        rows.append([r["model"], f"{r['value']:g}{_v(r['unit']) or ''}", describe_setting(r), who,
                     f"{r['source']} p.{r['page']}"])
    return rows
