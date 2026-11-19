import chromadb


# Create a persistent ChromaDB client.
# "Persistent" means data is saved to disk in ./chroma_db/
# and survives between runs. Without this, all data would be lost on exit.
client = chromadb.PersistentClient(
    path="./chroma_db"
)


# Get or create the collection for our legal documents.
# A collection is like a table in a traditional database — it holds
# a set of vectors along with their text and metadata.
# hnsw:space="cosine" tells ChromaDB to use cosine similarity for searches.
collection = client.get_or_create_collection(
    name="indian_legal_documents",
    metadata={"hnsw:space": "cosine"}
)


def store_embeddings(embedded_chunks):
    """
    Store embedded chunks in ChromaDB.

    We use upsert (insert or update) so that re-running main.py
    doesn't create duplicate entries — it just overwrites existing IDs.

    Chunks are written in batches of 100 to avoid memory issues
    with very large document sets.
    """

    if not embedded_chunks:
        print("No embeddings to store.")
        return

    # Process in batches to avoid sending too much data at once
    batch_size = 100

    for start in range(0, len(embedded_chunks), batch_size):

        batch = embedded_chunks[start:start + batch_size]

        # ChromaDB requires separate lists for IDs, texts, vectors, and metadata
        ids = [
            chunk["id"]
            for chunk in batch
        ]

        texts = [
            chunk["text"]
            for chunk in batch
        ]

        # ChromaDB needs Python lists, not NumPy arrays
        embeddings = [
            chunk["embedding"].tolist()
            for chunk in batch
        ]

        metadatas = [
            chunk["metadata"]
            for chunk in batch
        ]

        # upsert = insert if new, update if the ID already exists
        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

    print("Embeddings stored successfully!")


def get_collection_count():
    """Return the total number of chunks currently stored in ChromaDB."""

    return collection.count()
