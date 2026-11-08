from src.document_loader import load_all_documents
from src.text_chunker import chunk_documents
from src.embeddings import generate_embeddings
from src.vector_store import (
    store_embeddings,
    get_collection_count
)


print("=== AI LEGAL DOCUMENT ASSISTANT ===")


# STEP 1: Load PDFs
documents = load_all_documents()

print("\nTotal pages:", len(documents))


# STEP 2: Create chunks
chunks = chunk_documents(
    documents,
    chunk_size=120,
    overlap=25
)

print("Total chunks:", len(chunks))


# STEP 3: Generate embeddings
embedded_chunks = generate_embeddings(chunks)

print("Total embedded chunks:", len(embedded_chunks))


# STEP 4: Store in ChromaDB
store_embeddings(embedded_chunks)


# STEP 5: Verify database
print("\n=== VECTOR DATABASE DETAILS ===")

print("Collection count:", get_collection_count())

print("\nData ingestion completed!")