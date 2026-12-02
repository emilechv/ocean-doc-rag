# ocean-doc-rag

Question answering over research papers on machine-learning forecasting of sea surface
temperature (SST), with answers grounded in the papers and cited down to the page.
Built with the Mistral API (`mistral-embed` + `mistral-small`).

**Context.** In a student project on high-resolution SST forecasting (Anemoi/AIFS), the
literature is spread over many long papers. This tool answers technical questions
("which loss does AIFS use?", "which SST product is used for training?") and points to
the exact paper and page, so every answer can be checked.

## How it works

```
Indexing (once)    PDF papers ─► pages (references cut) ─► chunks ~2000 chars, 200 overlap ─► mistral-embed ─► embeddings.npy
Query (each time)  question ─► mistral-embed ─► cosine top-5 (NumPy) ─► numbered excerpts ─► mistral-small ─► answer with [n] citations
```

| File | Role |
|---|---|
| `src/ingest.py` | Extract text page by page, drop the reference list, chunk with overlap |
| `src/embed.py` | Batched Mistral embeddings with retries, normalised and saved as `.npy` |
| `src/retrieve.py` | Exact cosine search (one matrix-vector product) |
| `src/answer.py` | Grounded prompt, explicit refusal, citation checks |
| `src/app.py` | Command line; writes one JSON trace per question in `logs/` |
| `src/evaluate.py` | Retrieval recall@1/3/5 on hand-written questions |

## Design choices

- **Chunking page by page**, so every excerpt cites an exact page.
- **Reference lists removed**: lists of paper titles resemble many questions but never contain answers.
- **No vector database or framework**: for a few thousand chunks, exact NumPy search takes milliseconds and keeps every step inspectable.
- **Explicit refusal**: the model must answer "I don't know based on the provided papers." when the excerpts do not contain the answer.
- **Citations are checked, not trusted**: answers without citations or citing a non-existent excerpt are flagged.
- **Basic prompt-injection guard**: the prompt states that excerpts are data, not instructions.
- **Tracing**: each question is logged (retrieved chunks and scores, answer, tokens, latency) for debugging and evaluation.

## Quickstart (Windows, conda)

```
conda activate oceanrag
pip install -r requirements.txt
copy .env.example .env          REM then put your MISTRAL_API_KEY in .env
REM put PDF papers in data\raw\
python src\app.py build
python src\app.py ask "Which loss function is used to train AIFS?"
python src\app.py ask "..." --show-chunks
python src\evaluate.py
```

## Evaluation

`eval/questions.json` holds questions whose answer location is known (paper, optionally page).
`src/evaluate.py` reports whether that location is retrieved in the top 1/3/5.

| Setting | recall@1 | recall@3 | recall@5 |
|---|---|---|---|
| chunks 2000/200, top-5 | _to measure_ | | |

## Known limitations

- Two-column layouts, equations and tables are poorly extracted by `pypdf`.
- Questions that need to combine several papers are only partly handled by a single top-5 search.
- The evaluation set is small and hand-written.

## Next steps

- Synthetic evaluation set (LLM-generated questions per chunk) to measure recall on 100+ questions.
- Compare chunk sizes, query reformulation and hybrid search (embeddings + BM25).
- Tool calling (agent) to query SST data files, not only papers.

The papers are not redistributed here: download them into `data/raw/` and respect their licences.
