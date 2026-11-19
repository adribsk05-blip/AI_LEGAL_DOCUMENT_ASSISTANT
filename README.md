# AI Legal Document Assistant

A retrieval-augmented generation (RAG) assistant for Indian legal documents. It ingests PDF statutes, chunks and embeds them, stores them in a local vector database, and retrieves the most relevant provisions for a user's question.

The project is built incrementally as a learning exercise. Document ingestion and semantic retrieval are complete; Gemini-based answer generation is the next phase.

## Features

- Loads PDFs page by page with source and page metadata
- Splits documents into overlapping word-based chunks
- Generates 384-dimensional embeddings with `sentence-transformers/all-MiniLM-L6-v2`
- Stores embeddings persistently in ChromaDB using cosine similarity
- Semantic search over legal provisions with source and page references
- Interactive command-line search tool

## How It Works

```
PDF documents
    -> document_loader.py   (extract text + page metadata)
    -> text_chunker.py      (split into overlapping chunks)
    -> embeddings.py        (encode chunks as vectors)
    -> vector_store.py      (persist in ChromaDB)
    -> retriever.py         (embed question, query top-k chunks)
    -> generator.py         (planned: Gemini answers from retrieved context)
```

## Project Structure

```
AI_LEGAT_DOCUMENT_ASSISTANT/
├── data/documents/          # Source PDFs (Companies Act, CGST Act, Motor Vehicles Act)
├── chroma_db/               # Persistent ChromaDB storage
├── src/
│   ├── document_loader.py   # PDF text extraction
│   ├── text_chunker.py      # Word-based chunking with overlap
│   ├── embeddings.py        # SentenceTransformer embedding model
│   ├── vector_store.py      # ChromaDB collection and storage
│   └── retriever.py         # Semantic search
├── main.py                  # Ingestion pipeline
├── search_test.py           # Interactive retrieval demo
├── requirements.txt
├── .env.example             # Environment variable template
└── README.md
```

## Requirements

- Python 3.10+
- The dependencies in `requirements.txt`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Setup

Place PDF documents in `data/documents/`.

For the upcoming Gemini generation phase, create a local environment file:

```bash
cp .env.example .env
```

Set your Gemini API key in `.env`:

```
GEMINI_API_KEY=your_gemini_api_key_here
```

Create a key at https://aistudio.google.com/apikey. The real `.env` is excluded by `.gitignore`; never commit it.

## Usage

### 1. Ingest documents

```bash
python main.py
```

This loads every PDF, creates chunks (`chunk_size=120`, `overlap=25` in `main.py`), generates embeddings, and upserts them into the `indian_legal_documents` collection. Re-running the pipeline updates existing chunk IDs.

### 2. Search documents

```bash
python search_test.py
```

Enter a legal question and the tool prints the top 3 matching chunks with their source file, page range, cosine distance, and text.

## Configuration

| Setting | Value | Location |
|---|---|---|
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` | `src/embeddings.py` |
| Vector database | ChromaDB, persistent at `./chroma_db` | `src/vector_store.py` |
| Collection | `indian_legal_documents` | `src/vector_store.py` |
| Similarity | Cosine | `src/vector_store.py` |
| Chunk size / overlap | 120 / 25 words | `main.py` |
| Retrieval depth | `top_k=3` by default | `src/retriever.py` |

If you change the chunk size or embedding model, re-run `python main.py` so stored vectors stay consistent.

## Roadmap

- [x] Phase 1-4: PDF loading, chunking, embeddings, vector storage
- [x] Phase 5-6: Semantic retrieval and search interface
- [ ] Phase 7: Connect Gemini with RAG
  - Build a numbered context from retrieved chunks
  - Prompt Gemini to answer strictly from the provided excerpts
  - Return answers with source names and page references
  - Refuse questions not covered by the documents
- [ ] Phase 8: API/UI, conversation memory, evaluation set

## Disclaimer

This project is for educational purposes. It is not a substitute for professional legal advice.
