import chromadb


# Create a persistent database.
# Data will be saved locally in this folder.
client = chromadb.PersistentClient(
    path="./chroma_db"
)


# Create or access our legal documents collection.
collection = client.get_or_create_collection(
    name="indian_legal_documents",
    metadata={"hnsw:space": "cosine"}
)


def store_embeddings(embedded_chunks):

    if not embedded_chunks:
        print("No embeddings to store.")
        return

    batch_size = 100

    for start in range(0, len(embedded_chunks), batch_size):

        batch = embedded_chunks[start:start + batch_size]

        ids = [
            chunk["id"]
            for chunk in batch
        ]

        texts = [
            chunk["text"]
            for chunk in batch
        ]

        embeddings = [
            chunk["embedding"].tolist()
            for chunk in batch
        ]

        metadatas = [
            chunk["metadata"]
            for chunk in batch
        ]

        # Upsert inserts new records or updates existing IDs.
        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

    print("Embeddings stored successfully!")


def get_collection_count():

    return collection.count()