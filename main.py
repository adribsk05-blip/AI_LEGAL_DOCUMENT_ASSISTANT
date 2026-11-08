from src.document_loader import load_all_documents
from src.text_chunker import chunk_documents
from src.embeddings import generate_embeddings


print("=== AI LEGAL DOCUMENT ASSISTANT ===")


# STEP 1: Load documents
documents = load_all_documents()

print("\nTotal pages:", len(documents))


# STEP 2: Generate chunks
chunks = chunk_documents(
    documents,
    chunk_size=400,
    overlap=80
)

print("Total chunks:", len(chunks))


# STEP 3: Generate embeddings
embedded_chunks = generate_embeddings(chunks)

print("Total embedded chunks:", len(embedded_chunks))


# STEP 4: Inspect one embedding
if embedded_chunks:

    sample = embedded_chunks[0]

    print("\n=== EMBEDDING DETAILS ===")

    print("Chunk ID:", sample["id"])

    print("Source:", sample["metadata"]["source"])

    print("Embedding dimensions:", sample["embedding"].shape)

    print("\nFirst 10 vector values:")

    print(sample["embedding"][:10])

else:
    print("No embeddings generated.")