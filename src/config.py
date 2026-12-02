"""Shared settings and the Mistral client."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
INDEX_DIR = ROOT / "data" / "index"
LOG_DIR = ROOT / "logs"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
VECTORS_PATH = INDEX_DIR / "embeddings.npy"

# Chunking: ~2000 characters is roughly 500 tokens of English text.
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 200

EMBED_MODEL = "mistral-embed"
CHAT_MODEL = "mistral-small-latest"
TOP_K = 5
TEMPERATURE = 0.1  # low: we want faithful, repeatable answers, not creativity

load_dotenv(ROOT / ".env")


def get_client():
    """Create the Mistral client. Imported lazily so ingest.py works without a key."""
    try:
        from mistralai import Mistral
    except ImportError:  # newer SDK layout
        from mistralai.client import Mistral
    key = os.environ.get("MISTRAL_API_KEY")
    if not key:
        raise RuntimeError("MISTRAL_API_KEY missing: put it in a .env file at the project root.")
    return Mistral(api_key=key)
