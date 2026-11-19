from src.embeddings import generate_query_embedding
from src.vector_store import collection


def retrieve_documents(query, top_k=3, source=None):
    """
    Retrieve the most relevant document chunks for a user's question.

    This is the "R" in RAG — the Retrieval step.
    It converts the query into an embedding and finds the chunks in ChromaDB
    whose embeddings are most similar (smallest cosine distance).

    Args:
        query:  the user's natural language question
        top_k:  how many chunks to return (default 3)
        source: optional filename to restrict search to one document
    """

    # Reject empty queries before hitting the database
    if not query.strip():
        return []

    # Avoid querying an empty database
    if collection.count() == 0:
        print("Vector database is empty!")
        return []

    # Step 1: Convert the question into the same vector space as the documents.
    # We use the same embedding model that was used during ingestion.
    query_embedding = generate_query_embedding(query)

    # Step 2: Build optional metadata filters.
    # This allows the user to search within a single document if needed.
    query_filters = {}

    if source:
        # ChromaDB metadata filter syntax: {"where": {"field": "value"}}
        query_filters["where"] = {
            "source": source
        }

    # Step 3: Search ChromaDB for the top_k most similar chunks.
    # ChromaDB returns results sorted by ascending cosine distance
    # (lower distance = more similar).
    results = collection.query(
        query_embeddings=[query_embedding],
        # Cap at collection size to avoid errors when top_k > stored chunks
        n_results=min(top_k, collection.count()),
        **query_filters
    )

    # Step 4: Reformat the results into a clean list of dictionaries.
    # ChromaDB returns nested lists (one per query), so we index [0]
    # to get results for our single query.
    retrieved_documents = []

    for i in range(len(results["ids"][0])):

        retrieved_documents.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]  # cosine distance (0 = identical)
        })

    return retrieved_documents
