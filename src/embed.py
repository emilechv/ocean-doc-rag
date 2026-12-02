"""Step 2: chunks -> embedding matrix saved to disk (our "vector index")."""
import json
import time

import numpy as np

from config import CHUNKS_PATH, EMBED_MODEL, VECTORS_PATH, get_client

BATCH_SIZE = 32  # several texts per API call: faster than one call per chunk


def embed_texts(texts: list[str], client=None, retries: int = 4, verbose: bool = False) -> np.ndarray:
    """Embed a list of texts in batches, retrying on transient errors (rate limits...)."""
    client = client or get_client()
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        for attempt in range(retries):
            try:
                resp = client.embeddings.create(model=EMBED_MODEL, inputs=batch)
                vectors.extend(d.embedding for d in resp.data)
                break
            except Exception as err:  # noqa: BLE001 - we retry any API error, then give up
                if attempt == retries - 1:
                    raise
                wait = 2 ** attempt
                print(f"  API error ({err}); retry in {wait}s")
                time.sleep(wait)
        if verbose:
            print(f"  embedded {min(i + BATCH_SIZE, len(texts))}/{len(texts)}")
    return normalize(np.array(vectors, dtype=np.float32))


def normalize(m: np.ndarray) -> np.ndarray:
    """Unit-length rows: cosine similarity then becomes a plain dot product."""
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.clip(norms, 1e-12, None)


def main():
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    vectors = embed_texts([c["text"] for c in chunks], verbose=True)
    np.save(VECTORS_PATH, vectors)  # row i <-> chunks[i]
    print(f"Index: {vectors.shape[0]} vectors of dimension {vectors.shape[1]} -> {VECTORS_PATH}")


if __name__ == "__main__":
    main()
