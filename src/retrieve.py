"""Step 3: question -> top-k most similar chunks (exact cosine search with NumPy)."""
import json

import numpy as np

from config import CHUNKS_PATH, TOP_K, VECTORS_PATH
from embed import embed_texts


class Retriever:
    """Loads the index once, then answers many queries.

    For a few thousand chunks, exact search (one matrix-vector product) takes
    milliseconds, so a vector database would add complexity without benefit.
    """

    def __init__(self, client=None):
        self.chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
        self.vectors = np.load(VECTORS_PATH)
        self.client = client
        assert len(self.chunks) == len(self.vectors), "index out of sync: rebuild it"

    def search(self, question: str, k: int = TOP_K) -> list[dict]:
        q = embed_texts([question], client=self.client)[0]
        scores = self.vectors @ q                # cosine similarity (rows are normalized)
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]
