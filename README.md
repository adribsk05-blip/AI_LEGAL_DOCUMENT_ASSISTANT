# AI Legal Document Assistant

A retrieval-augmented generation (RAG) assistant for Indian legal documents. It ingests PDF statutes, splits them into chunks, embeds those chunks locally, stores them in a persistent vector database, and answers natural-language questions using only the retrieved provisions.

The current corpus covers the Companies Act 2013, the Central Goods and Services Tax Act 2017, and the Motor Vehicles Act 1988.

## Status

End-to-end pipeline complete: ingestion, semantic retrieval, and Gemini-generated answers with source citations. There is no API or web interface yet — every entry point is a command-line script.

## How it works

```
data/documents/*.pdf
        │
        ▼
src/document_loader.py     extract text per page (+ source, page number)
        │
        ▼
src/text_chunker.py        word-based overlapping chunks (+ page range)
        │
        ▼
src/embeddings.py          encode to 384-dim normalized vectors
        │
        ▼
src/vector_store.py        upsert into ChromaDB at ./chroma_db
        │
        ▼
src/retriever.py           embed question, fetch top-k nearest chunks
        │
        ▼
src/generator.py           prompt Gemini with the excerpts, return cited answer
```

## Project structure

```
AI_LEGAT_DOCUMENT_ASSISTANT/
├── data/documents/          # Source PDFs
├── chroma_db/               # Persistent ChromaDB storage (committed)
├── docs/
│   └── ARCHITECTURE.md      # Module-level technical reference
├── src/
│   ├── document_loader.py   # PDF text extraction, page metadata
│   ├── text_chunker.py      # Word-based chunking with overlap
│   ├── embeddings.py        # SentenceTransformer model + encoding
│   ├── vector_store.py      # ChromaDB client, collection, upserts
│   ├── retriever.py         # Semantic search over the collection
│   └── generator.py         # Gemini prompt construction and calls
├── main.py                  # Ingestion pipeline (run first)
├── search_test.py           # Retrieval-only interactive search
├── qa_pipeline.py           # Full RAG question answering
├── requirements.txt
├── .env.example
└── README.md
```

## Requirements

- Python 3.10 or newer (last run on 3.14)
- Dependencies in `requirements.txt`
- A Gemini API key from https://aistudio.google.com/apikey

The first ingestion run downloads the `all-MiniLM-L6-v2` model from Hugging Face, so it needs network access.

## Setup

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies and configure the key:

```bash
pip install -r requirements.txt
cp .env.example .env      # Windows: copy .env.example .env
```

Then set your key in `.env`:

```
GEMINI_API_KEY=your_gemini_api_key_here
```

`.env` is gitignored. Do not commit it.

## Usage

### 1. Ingest documents

Put PDFs in `data/documents/`, then:

```bash
python main.py
```

This loads every PDF, chunks it with `chunk_size=120` and `overlap=25`, embeds the chunks, and upserts them into the `indian_legal_documents` collection. It prints the final record count.

**Only needed when the corpus or chunk settings change.** Chunk IDs are sequential (`chunk_1`, `chunk_2`, …), so adding or removing a PDF shifts every later ID. Before re-ingesting a changed corpus, delete `chroma_db/` to avoid stale records:

```bash
rm -rf chroma_db          # Windows: Remove-Item -Recurse -Force chroma_db
```

### 2. Search without generating an answer

```bash
python search_test.py
```

Prints the top 3 chunks with chunk ID, source file, page range, cosine distance, and the first 700 characters of text. Enter `exit` to quit.

### 3. Ask questions (RAG)

```bash
python qa_pipeline.py
```

Retrieves the top 3 chunks, sends them to Gemini with a prompt that restricts the answer to those excerpts, and prints the answer with source and page references. Enter `exit` to quit.

## Configuration

| Setting | Value | Location |
|---|---|---|
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` | `src/embeddings.py` |
| LLM | `gemini-3.5-flash-lite` | `src/generator.py` |
| Vector database | ChromaDB, persistent at `./chroma_db` | `src/vector_store.py` |
| Collection | `indian_legal_documents` | `src/vector_store.py` |
| Similarity metric | Cosine | `src/vector_store.py` |
| Upsert batch size | 100 | `src/vector_store.py` |
| Chunk size / overlap | 120 / 25 words | `main.py` |
| Retrieval depth | `top_k=3` | `qa_pipeline.py`, `search_test.py` |

Chunk metadata stored per record: `source` (PDF filename), `page_start`, `page_end`.

If you change the chunk size, overlap, or embedding model, delete `chroma_db/` and re-run `python main.py`. Stored vectors are only comparable when they come from the same model, and old chunk boundaries become invalid.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `KeyError: 'GEMINI_API_KEY'` | `.env` missing or the key is unset. Copy `.env.example` to `.env`. |
| `Vector database is empty!` | Run `python main.py` before searching. |
| `No PDF documents found!` | `data/documents/` has no `.pdf` files, or you are running from another directory. |
| Answers cite the wrong page | Chunks span page boundaries; `page_start`–`page_end` is the range the chunk touches, not a single page. See `docs/ARCHITECTURE.md`. |
| Stale or duplicated results | Re-ingested without clearing `chroma_db/`. Delete it and re-run ingestion. |

## Roadmap

- [x] PDF loading with page metadata
- [x] Word-based chunking with overlap
- [x] Local embeddings
- [x] Persistent vector storage
- [x] Semantic retrieval
- [x] Retrieval-only search tool
- [x] Gemini answer generation with citations
- [ ] Stable content-hashed chunk IDs
- [ ] Reranking before generation
- [ ] API or web UI
- [ ] Conversation memory
- [ ] Evaluation set and automated tests

## Documentation

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the module reference, data contracts between stages, design decisions, and known limitations.

## Disclaimer

For educational purposes only. It is not a substitute for professional legal advice, and generated answers can be wrong even when sources are cited. Always verify against the official statute text.
