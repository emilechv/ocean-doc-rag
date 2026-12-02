"""Command-line entry point.

    python src/app.py build                 # ingest PDFs + build the vector index
    python src/app.py ask "your question"   # answer with citations
    python src/app.py ask "..." --show-chunks
"""
import argparse
import json
import time
from datetime import datetime

from config import LOG_DIR, get_client


def build():
    import embed
    import ingest
    ingest.main()
    embed.main()


def ask(question: str, show_chunks: bool = False):
    from answer import answer
    from retrieve import Retriever

    client = get_client()
    t0 = time.perf_counter()
    chunks = Retriever(client).search(question)
    retrieval_s = time.perf_counter() - t0
    result = answer(question, chunks, client)

    print("\n" + result["answer"] + "\n")
    print("Sources:")
    for i, c in enumerate(chunks, start=1):
        print(f"  [{i}] {c['source']}, page {c['page']}  (score {c['score']:.3f})")
        if show_chunks:
            print("      " + c["text"][:300].replace("\n", " ") + "...")
    for w in result["warnings"]:
        print(f"WARNING: {w}")

    # One JSON trace per question: the starting point for debugging and evaluation.
    LOG_DIR.mkdir(exist_ok=True)
    trace = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "retrieved": [{k: c[k] for k in ("id", "source", "page", "score")} for c in chunks],
        "retrieval_s": round(retrieval_s, 2),
        **result,
    }
    path = LOG_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(trace, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="RAG over SST forecasting papers")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="ingest PDFs and build the index")
    p_ask = sub.add_parser("ask", help="ask a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--show-chunks", action="store_true")
    args = parser.parse_args()
    if args.cmd == "build":
        build()
    else:
        ask(args.question, args.show_chunks)


if __name__ == "__main__":
    main()
