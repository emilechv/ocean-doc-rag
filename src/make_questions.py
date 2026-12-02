"""Generate a synthetic evaluation set: one question per sampled chunk.

For each sampled chunk, the LLM writes a specific question that this excerpt answers.
The chunk's paper and page become the expected answer location, so retrieval
recall can be measured on many questions without writing them by hand.

    python src/make_questions.py            # 50 questions -> eval/questions_synthetic.json
    python src/make_questions.py --n 100

Caveat: questions written from a chunk tend to reuse its wording, which makes
retrieval easier than with real user questions. Read and fix a sample by hand.
"""
import argparse
import json
import random

from config import CHAT_MODEL, CHUNKS_PATH, ROOT, get_client

PROMPT = """Here is an excerpt from a research paper on ML-based ocean or weather forecasting.

<excerpt>
{text}
</excerpt>

Write ONE question that a researcher could ask and that this excerpt answers precisely.
Rules:
- Specific and factual (a method, dataset, resolution, metric, number, design choice).
- Understandable without seeing the excerpt: never write "this paper", "the authors",
  "this study", "the excerpt", "the figure"; name the model or dataset instead.
- Do not copy whole phrases from the excerpt; rephrase as a user would.
- If the excerpt has no precise factual content (acknowledgements, affiliations,
  table of contents, garbled text), answer exactly: SKIP
Reply with the question only."""

BANNED = ("this paper", "the authors", "this study", "the excerpt", "this work", "the figure")


def is_valid(q: str) -> bool:
    q_low = q.lower()
    return (q != "SKIP" and q.endswith("?") and 25 <= len(q) <= 250
            and not any(b in q_low for b in BANNED))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50, help="number of chunks to sample")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    candidates = [c for c in chunks if len(c["text"]) > 500]  # skip short fragments
    random.Random(args.seed).shuffle(candidates)
    client = get_client()

    items, skipped = [], 0
    for c in candidates:
        if len(items) >= args.n:
            break
        resp = client.chat.complete(model=CHAT_MODEL, temperature=0.3,
                                    messages=[{"role": "user", "content": PROMPT.format(text=c["text"])}])
        q = resp.choices[0].message.content.strip().strip('"')
        if is_valid(q):
            items.append({"question": q, "source": c["source"], "page": c["page"], "chunk_id": c["id"]})
            print(f"[{len(items)}/{args.n}] {q}")
        else:
            skipped += 1

    out = ROOT / "eval" / "questions_synthetic.json"
    out.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{len(items)} questions saved to {out} ({skipped} rejected)")


if __name__ == "__main__":
    main()
