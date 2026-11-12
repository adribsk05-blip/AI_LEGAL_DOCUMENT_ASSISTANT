from src.embeddings import generate_query_embedding
from src.vector_store import collection


def retrieve_documents(query, top_k=3, source=None):
    """
    Retrieve the most relevant document chunks
    for a user's question.
    """

    if not query.strip():
        return []

    if collection.count() == 0:
        print("Vector database is empty!")
        return []

    # Step 1: Convert question into an embedding
    query_embedding = generate_query_embedding(query)

    # Step 2: Prepare search filters
    query_filters = {}

    if source:
        query_filters["where"] = {
            "source": source
        }

    # Step 3: Search ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        **query_filters
    )

    # Step 4: Format retrieved results
    retrieved_documents = []

    for i in range(len(results["ids"][0])):

        retrieved_documents.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })

    return retrieved_documents