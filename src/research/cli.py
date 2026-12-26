# Research mode from the command line (opt-in; main.py is unchanged).
#
#   python -m src.research.cli status
#   python -m src.research.cli backfill [--sources a.pdf b.pdf] [--max-units 5] [--extractor rules]
#   python -m src.research.cli ask "What does the model that extends X reach on Y?" [--sources ...] [--no-graph]
#   python -m src.research.cli report "Compare X and Y" --out report.pdf [--sources ...]
#   python -m src.research.cli rebuild-graph
#
# --raw, --index and --research choose the folders, so experiments can run in a separate
# location without touching data/raw, data/indexes or data/research.

import argparse
import json
import sys

from config import settings as cfg


def build(args):
    from src.pipeline.rag_pipeline import RAGPipeline
    from src.research.service import ResearchService

    pipeline = RAGPipeline()
    loaded, added = pipeline.sync_folder(args.raw, args.index)
    print(f"Index {'loaded' if loaded else 'built'} ({len(pipeline.files)} files; newly indexed: {added or 'none'})",
          file=sys.stderr)
    return ResearchService(pipeline, args.raw, args.research, args.graph, args.extractor)


def print_result(r: dict):
    print(f"\nQuestion: {r['question']}\nScope: {', '.join(r['scope'])}\nStatus: {r['status']}  "
          f"(plan: {r['plan']['kind']}, searcher: {r['searcher']}, {r['seconds']} s)")
    for w in r["warnings"]:
        print(f"Warning: {w}")
    print("\nHops:")
    for h in r["hops"]:
        print(f"  {h['hop']}. [{h['kind']}] {h['query']}")
        pages = ", ".join(f"{e['source']} p.{e['page']}" for e in h["evidence"]) or "none"
        found = f"  -> {h['result']}" if h.get("result") else ""
        print(f"     evidence: {pages}  stop: {h.get('stop_reason')}{found}")
    print("\nFindings:")
    for f in r["findings"]:
        print(f"  - {f['text']} {''.join(f'[{n}]' for n in f['refs'])}  ({f['verification']})")
    if r.get("prose"):
        print("\nModel answer (each sentence checked):")
        for s in r["prose"]["sentences"]:
            print(f"  {s['text']}  ({s['verification']})")
    if r["uncertainty"]:
        print(f"\n{r['uncertainty']}")
    if r["entities"]["resolved"] or r["entities"]["unresolved"]:
        print("\nEntities:")
        for e in r["entities"]["resolved"]:
            print(f"  same entity: {' = '.join(e['names'])}")
        for u in r["entities"]["unresolved"]:
            print(f"  kept apart (unresolved): {' / '.join(u['names'])} ({u['reason']})")
    print("\nReferences:")
    for ref in r["references"]:
        print(f"  [{ref['n']}] {ref['source']}, page {ref['page']}: \"{ref['quote']}\"")
    missing = r["capabilities"]["missing"]
    if missing:
        print(f"\nNot available: {'; '.join(missing)}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.research.cli", description="ResearchLens research mode")
    parser.add_argument("--raw", default=cfg.RAW_DIR)
    parser.add_argument("--index", default=cfg.INDEX_DIR)
    parser.add_argument("--research", default=cfg.RESEARCH_DIR)
    parser.add_argument("--graph", default=cfg.GRAPH_BACKEND, choices=["local", "neo4j", "off"])
    parser.add_argument("--extractor", default=cfg.RESEARCH_EXTRACTOR, choices=["llm", "rules"])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    b = sub.add_parser("backfill")
    b.add_argument("--sources", nargs="*")
    b.add_argument("--max-units", type=int, default=cfg.EXTRACT_MAX_UNITS)
    for name in ("ask", "report"):
        p = sub.add_parser(name)
        p.add_argument("question")
        p.add_argument("--sources", nargs="*")
        p.add_argument("--no-graph", action="store_true")
        p.add_argument("--generate", action="store_true", help="also let the local LLM write a (checked) answer")
        p.add_argument("--json", action="store_true")
        if name == "report":
            p.add_argument("--out", default="research_report.pdf")
        else:
            p.add_argument("--single", action="store_true", help="one search, no multi-hop plan")
            p.add_argument("--require-graph", action="store_true")
    sub.add_parser("rebuild-graph")
    args = parser.parse_args(argv)

    service = build(args)
    if args.command == "status":
        print(json.dumps(service.status(), indent=2))
    elif args.command == "backfill":
        print(json.dumps(service.backfill(args.sources, args.max_units), indent=2))
    elif args.command == "rebuild-graph":
        if service.graph is None:
            print(f"No graph: {service.graph_reason}")
            return 1
        service.kb.rebuild_graph(service.graph)
        print(json.dumps(service.graph.stats(), indent=2))
    elif args.command == "ask":
        r = service.ask(args.question, args.sources, not args.no_graph, not args.single, args.require_graph,
                        args.generate)
        print(json.dumps(r, indent=2, default=str) if args.json else "", end="")
        if not args.json:
            print_result(r)
    elif args.command == "report":
        out = service.report(args.question, args.out, args.sources, not args.no_graph, args.generate)
        if args.json:
            print(json.dumps(out, indent=2, default=str))
        else:
            print_result(out["result"])
            print(f"\nReport written to {out['path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
