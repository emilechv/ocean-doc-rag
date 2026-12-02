"""Step 1: PDF papers -> clean, citable chunks (source + page)."""
import json
import re
from pathlib import Path

from pypdf import PdfReader

from config import CHUNK_OVERLAP, CHUNK_SIZE, CHUNKS_PATH, INDEX_DIR, RAW_DIR

# A line that is only "References" / "Bibliography" marks the start of the reference list.
REFERENCES_RE = re.compile(r"^\s*(\d+\.?\s*)?(references|bibliography|literature cited)\s*$",
                           re.IGNORECASE | re.MULTILINE)


def clean(text: str) -> str:
    text = re.sub(r"-\n(\w)", r"\1", text)   # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)       # collapse spaces
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def extract_pages(pdf_path: Path) -> list[dict]:
    """Text of each page, stopping at the reference list.

    Why cut references: a page full of paper titles looks similar to many questions
    and pollutes retrieval, while it never contains the answer itself.
    """
    pages = []
    reader = PdfReader(pdf_path)
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        match = REFERENCES_RE.search(text)
        if match:
            text = text[: match.start()]
        text = clean(text)
        if len(text) > 100:  # skip near-empty pages (figures, blank pages)
            pages.append({"source": pdf_path.name, "page": i, "text": text})
        if match:
            break
    return pages


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Fixed-size windows with overlap, cut at a sentence end when one is close.

    Overlap keeps a fact that straddles two windows intact in at least one of them.
    """
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(". ", start + int(size * 0.6), end)
            if cut != -1:
                end = cut + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_chunks(raw_dir: Path = RAW_DIR) -> list[dict]:
    """Chunk page by page so every chunk can cite an exact page."""
    chunks = []
    for pdf in sorted(raw_dir.glob("*.pdf")):
        for page in extract_pages(pdf):
            for j, text in enumerate(chunk_text(page["text"])):
                chunks.append({
                    "id": f"{pdf.stem}-p{page['page']}-{j}",
                    "source": page["source"],
                    "page": page["page"],
                    "text": text,
                })
    return chunks


def main():
    chunks = build_chunks()
    if not chunks:
        raise SystemExit(f"No text extracted: put PDF files in {RAW_DIR}")
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    n_docs = len({c["source"] for c in chunks})
    print(f"{len(chunks)} chunks from {n_docs} documents -> {CHUNKS_PATH}")


if __name__ == "__main__":
    main()
