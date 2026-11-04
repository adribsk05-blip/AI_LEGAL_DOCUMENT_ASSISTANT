from src.document_loader import load_all_documents
from src.text_chunker import chunk_documents


print("=== AI LEGAL DOCUMENT ASSISTANT ===")

# Step 1: Load PDF documents
documents = load_all_documents()

print("\nTotal pages extracted:", len(documents))


# Step 2: Create chunks
chunks = chunk_documents(
    documents,
    chunk_size=400,
    overlap=80
)

print("Total chunks generated:", len(chunks))


# Step 3: Display a sample chunk
if chunks:

    print("\n=== SAMPLE CHUNK ===")

    first_chunk = chunks[0]

    print("Chunk ID:", first_chunk["id"])
    print("Source:", first_chunk["metadata"]["source"])
    print("Page range:",
          first_chunk["metadata"]["page_start"],
          "-",
          first_chunk["metadata"]["page_end"])

    print("\nChunk text:")
    print(first_chunk["text"][:1000])

else:
    print("No chunks generated.")