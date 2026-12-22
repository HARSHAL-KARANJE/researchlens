# For reading the PDF path from the command line
import sys

from src.agent.memory import Sessions
from src.pipeline.rag_pipeline import RAGPipeline


def main():
    # Use the given PDF, or sample.pdf by default
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/sample.pdf"

    rag = RAGPipeline()
    print(f"Reading {path} ...")
    count = rag.add_pdf(path)
    print(f"Ready ({count} chunks). Ask a question, follow-ups work, 'new' starts over, 'exit' quits.")

    # This conversation, so follow-ups like "what about its dropout rate?" work
    sessions = Sessions()
    session = "cli"

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if question.lower() == "new":
            sessions.clear(session)
            print("Conversation cleared.")
            continue
        if not question:
            continue

        print("Thinking ...")
        try:
            result = rag.ask(question, history=sessions.history(session))
        except RuntimeError as e:
            # e.g. Ollama isn't running
            print(f"Error: {e}")
            continue

        # Not refusals: a follow-up to "I don't know" has nothing to refer to
        if result["context"]:
            sessions.add(session, result["standalone_question"], result["answer"])
        if result["standalone_question"] != question:
            print(f"(searched as: {result['standalone_question']})")
        print(f"\nResearchLens: {result['answer']}")

        # Pages behind the answer, with a quote as proof
        if result["sources"]:
            if result["cited"]:
                print("\nSources:")
            else:
                print("\nSources (pages the answer was based on; the model didn't cite one):")
            for i, s in enumerate(result["sources"], 1):
                section = f", section {s['section']}" if s.get("section") else ""
                print(f"  [{i}] {s['source']}, page {s['page']}{section}  (score {s['score']:.2f})")
                print(f'      "{s["quote"]}"')

        # Pages we found but the answer didn't cite
        if result["retrieved"]:
            print("\nAlso retrieved, not cited:")
            for s in result["retrieved"]:
                print(f"  - {s['source']}, page {s['page']} (score {s['score']:.2f})")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        # Ctrl+C exits cleanly
        print()
