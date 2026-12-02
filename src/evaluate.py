"""Retrieval evaluation: is the expected paper (and page) in the top-k?

eval/questions.json is a list of
  {"question": "...", "source": "paper.pdf", "page": 7}   ("page" is optional)
Write questions whose answer you know and where it is in the papers.

    python src/evaluate.py          # recall@1, @3, @5
"""
import json

from config import ROOT, get_client
from retrieve import Retriever

KS = (1, 3, 5)


def is_hit(chunk: dict, item: dict) -> bool:
    if chunk["source"] != item["source"]:
        return False
    return "page" not in item or chunk["page"] == item["page"]


def main():
    import sys
    # Optional argument: another question file, e.g. eval/questions_synthetic.json
    path = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "eval/questions.json")
    items = json.loads(path.read_text(encoding="utf-8"))
    retriever = Retriever(get_client())
    hits = {k: 0 for k in KS}
    for item in items:
        results = retriever.search(item["question"], k=max(KS))
        rank = next((r for r, c in enumerate(results, start=1) if is_hit(c, item)), None)
        for k in KS:
            hits[k] += rank is not None and rank <= k
        print(f"{'OK ' if rank else 'MISS'} rank={rank}  {item['question'][:70]}")
    print()
    for k in KS:
        print(f"recall@{k}: {hits[k] / len(items):.2f}  ({hits[k]}/{len(items)})")


if __name__ == "__main__":
    main()
