# Architecture

Technical reference for the AI Legal Document Assistant. For setup and usage, see the [README](../README.md).

## 1. Purpose and scope

The system answers questions about a fixed corpus of Indian statutes using retrieval-augmented generation. Retrieval is local and deterministic; generation is delegated to Gemini.

Design constraints behind the current shape:

- No paid embedding API — embeddings run locally via `sentence-transformers`.
- Local, inspectable persistence — ChromaDB on disk, no server process.
- Citation-first answers — every retrieved chunk carries a source file and page range, and the prompt requires the model to cite them.
- Single-machine, single-process operation. No concurrency, auth, or multi-tenancy.

## 2. Pipeline overview

```
main.py
  ├─ document_loader.load_all_documents()   → list[page]
  ├─ text_chunker.chunk_documents()         → list[chunk]
  ├─ embeddings.generate_embeddings()      → list[embedded_chunk]
  └─ vector_store.store_embeddings()       → ChromaDB collection

qa_pipeline.py
  ├─ retriever.retrieve_documents()        → list[retrieved_chunk]
  └─ generator.generate_answer()           → str

search_test.py
  └─ retriever.retrieve_documents()        → printed results
```

Ingestion and querying are separate runs. The query side only reads `./chroma_db`.

## 3. Component reference

### 3.1 `src/document_loader.py`

| Item | Detail |
|---|---|
| `DOCUMENTS_DIR` | `Path("data/documents")` — relative to the process working directory |
| `load_single_pdf(pdf_path)` | Opens one PDF, returns one dict per non-empty page |
| `load_all_documents()` | Sorted glob of `*.pdf`, concatenates results |

Behaviour:

- Text extracted with `page.get_text("text", sort=True)`, stripped.
- Empty pages are skipped with a warning, so page numbering in the output is not necessarily contiguous.
- Per-file exceptions are caught and printed; the run continues with remaining files.
- `metadata.source` is `pdf_path.name` only — the filename, not the path.

Output shape:

```python
{
    "text": str,
    "metadata": {"source": str, "page": int, "total_pages": int}
}
```

### 3.2 `src/text_chunker.py`

| Item | Detail |
|---|---|
| `chunk_documents(documents, chunk_size=400, overlap=80)` | Returns overlapping word chunks |
| Validation | `chunk_size > 0`; `0 <= overlap < chunk_size` |

Behaviour:

- Groups pages by `metadata.source`, then chunk each document independently — a chunk never spans two PDFs.
- Flattens each page into `(word, page_number)` pairs, so page provenance survives chunking.
- Sliding window advances by `chunk_size - overlap` words. The final window ends at the last word and does not produce a trailing duplicate.
- `id` is a global counter across all documents: `chunk_1`, `chunk_2`, ….
- `page_start` / `page_end` are the first and last page numbers represented in the window. A chunk that begins near the bottom of page 4 and continues onto page 5 reports `4–5`.

Output shape:

```python
{
    "id": "chunk_7",
    "text": str,
    "metadata": {"source": str, "page_start": int, "page_end": int}
}
```

`total_pages` from the loader is discarded here.

### 3.3 `src/embeddings.py`

| Item | Detail |
|---|---|
| `MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` |
| `model` | Module-level `SentenceTransformer` instance |
| `generate_embeddings(chunks)` | Returns chunks with a 384-dim vector each |
| `generate_query_embedding(query)` | Returns a plain list for one string |

- Encoding uses `normalize_embeddings=True`, so vectors are unit length and cosine similarity equals the dot product.
- `generate_embeddings` keeps `show_progress_bar=True`; `generate_query_embedding` does not.
- The model loads at import time, so importing this module in a fresh environment triggers a Hugging Face download.

Output shape:

```python
{"id": str, "text": str, "metadata": dict, "embedding": numpy.ndarray}
```

### 3.4 `src/vector_store.py`

| Item | Detail |
|---|---|
| Client | `chromadb.PersistentClient(path="./chroma_db")`, created at import |
| Collection | `indian_legal_documents`, `{"hnsw:space": "cosine"}`, created at import |
| `store_embeddings(embedded_chunks)` | Upserts in batches of 100 |
| `get_collection_count()` | Returns record count |

- `upsert` rather than `add`: re-running ingestion with the same IDs overwrites records instead of failing. IDs are positional, though, so this only holds when the corpus and chunk settings are unchanged.
- Both paths are relative to the working directory. Running `python main.py` from another directory creates a second, empty store.
- The collection object is module-level state, imported directly by `retriever.py`.

### 3.5 `src/retriever.py`

| Item | Detail |
|---|---|
| `retrieve_documents(query, top_k=3, source=None)` | Returns nearest chunks |
| Guards | Blank query → `[]`; empty collection → message + `[]` |

- `n_results` is clamped to `min(top_k, collection.count())`.
- `source`, when passed, becomes a ChromaDB `where` filter on exact filename. Neither CLI exposes this parameter yet.
- Results preserve ChromaDB's ascending-distance order.

Output shape:

```python
{
    "id": str,
    "text": str,
    "metadata": {"source": str, "page_start": int, "page_end": int},
    "distance": float   # cosine distance; lower is more similar
}
```

### 3.6 `src/generator.py`

| Item | Detail |
|---|---|
| `build_prompt(query, retrieved_chunks)` | Numbered `[Source N: file, pages a-b]` blocks joined by `---` |
| `generate_answer(query, retrieved_chunks)` | Calls Gemini, returns `response.text` |
| Model | `gemini-3.5-flash-lite` |
| Client | `genai.Client` built at import from `GEMINI_API_KEY` |

The prompt instructs the model to answer only from the provided context, to say `"I could not find this in the provided documents."` when the context is insufficient, and to name the source and page for every answer.

Operational notes:

- `load_dotenv()` runs at import, so `.env` must exist before `generator` is imported. A missing key raises `KeyError: 'GEMINI_API_KEY'` at import, not at call time.
- With no retrieved chunks, `generate_answer` returns a fixed message without calling the API.
- API, network, quota, and safety-filter errors are not caught; they propagate to the CLI.

### 3.7 Entry points

| File | Role | Notes |
|---|---|---|
| `main.py` | Ingest | `chunk_size=120`, `overlap=25`; prints counts; run once per corpus version |
| `search_test.py` | Retrieve only | Top 3, prints 700-char excerpts and distances |
| `qa_pipeline.py` | Full RAG loop | Retrieve top 3 → generate → print; retrieval preview loop is commented out |

All three are top-level scripts with module-level side effects (no `if __name__ == "__main__"` guard), so importing them runs the pipeline.

## 4. Data contracts

| Stage | Producer | Shape | Consumed by |
|---|---|---|---|
| Page | `document_loader` | `{text, metadata{source, page, total_pages}}` | `text_chunker` |
| Chunk | `text_chunker` | `{id, text, metadata{source, page_start, page_end}}` | `embeddings` |
| Embedded chunk | `embeddings` | chunk + `embedding: ndarray[384]` | `vector_store` |
| Stored record | ChromaDB | id, document, embedding, metadata | `retriever` |
| Retrieved chunk | `retriever` | `{id, text, metadata, distance}` | `generator`, CLIs |

The only fields that survive from PDF to answer are `source`, `page_start`, and `page_end`.

## 5. Storage layout

```
chroma_db/
├── chroma.sqlite3              # collection metadata and record rows
└── <collection-uuid>/          # HNSW index segments
    ├── data_level0.bin
    ├── header.bin
    ├── length.bin
    ├── link_lists.bin
    └── index_metadata.pickle
```

The directory is committed to git so the corpus can be queried without re-ingesting. Treat it as a build artifact: delete and regenerate rather than hand-editing.

## 6. Design decisions

**Page-level loading, word-level chunking.** Page granularity gives answer citations. Word count avoids a tokenizer dependency; `chunk_size` is a rough proxy for model tokens, not an exact one.

**Local embeddings + Gemini generation.** Embeddings are the high-volume operation, so they stay local and free. Generation is low-volume and benefits from a stronger hosted model.

**Normalized vectors with cosine space.** Removes magnitude from similarity and lets the store use dot-product-style scoring.

**Metadata retained at every stage.** `source`, `page_start`, and `page_end` are threaded through chunking, storage, retrieval, and the prompt, which is what makes citations possible.

**Upsert-based ingestion.** Makes re-runs safe within one corpus version; the positional-ID caveat is documented in section 7.

## 7. Known limitations

| Limitation | Impact | Mitigation |
|---|---|---|
| Sequential chunk IDs (`chunk_N`) | Changing the corpus or chunk settings collides old and new records | Delete `chroma_db/` before re-ingesting; long term, hash chunk text for IDs |
| Page range is a span | A chunk touching two pages is cited as both, even if mostly from one | Acceptable for citations; split on page boundaries if exactness matters |
| Word-based chunking | Can cut a statutory section or proviso mid-sentence | Overlap limits the damage; legal-aware splitting is future work |
| Fixed `top_k=3` in CLIs | May miss relevant provisions or include irrelevant ones | Pass a larger `top_k`; add reranking |
| No distance threshold | Irrelevant chunks are still sent to the model | Rely on the prompt's "not found" instruction; add a cutoff |
| Prompt-only grounding | Cannot guarantee the model stays within context | Citations help verification; add answer validation |
| Import-time side effects | Missing key or missing model fails at import; scripts run on import | Acceptable for CLIs; convert to `main()` functions before reuse |
| Relative paths | Running from another directory reads/writes a different store | Run from the repo root; resolve paths against `__file__` later |
| Single-process local store | Concurrent ingestion/query may corrupt or lock | One run at a time |
| No automated tests | Regressions are only caught manually | Add pipeline tests with a tiny fixture PDF |
| `requirements.txt` is a full `pip freeze` | Includes transitive and unrelated packages; hard to audit | Pin direct dependencies separately |

## 8. Extension points

1. **Stable IDs** — `sha256(source + page_start + chunk_text[:64])` replaces the counter and makes upserts genuinely idempotent.
2. **Source-scoped search** — `retrieve_documents(..., source=...)` already works; expose it as a CLI flag.
3. **Reranking** — retrieve 20, rerank with a cross-encoder, generate from the top 3.
4. **Service layer** — wrap the pipeline in FastAPI; this requires removing import-time side effects and making the ChromaDB client injectable.
5. **Evaluation** — a question/expected-page set scored by retrieval hit rate, then answer accuracy.
