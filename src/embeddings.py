from sentence_transformers import SentenceTransformer


# The embedding model converts text into a numerical vector.
# "all-MiniLM-L6-v2" produces 384-dimensional vectors and is fast and lightweight.
# We use the same model for both documents and queries so their vectors
# live in the same vector space and can be compared meaningfully.
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Load the model once at module import time (not inside the functions)
# so it isn't reloaded on every call
model = SentenceTransformer(MODEL_NAME)


def generate_embeddings(chunks):
    """
    Generate embeddings for a list of document chunks.

    Each text chunk is converted into a 384-dimensional vector that
    captures the semantic meaning of the text.

    normalize_embeddings=True makes all vectors unit-length (length = 1),
    which makes cosine similarity equivalent to dot-product similarity
    and gives better results with ChromaDB's cosine space.
    """

    # Extract just the text from each chunk for batch encoding
    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    # Encode all texts at once — batch processing is much faster than one by one
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,     # return NumPy arrays (required by ChromaDB)
        normalize_embeddings=True, # unit-normalise for cosine similarity
        show_progress_bar=True     # show a progress bar in the terminal
    )

    # Attach the generated embedding back to each chunk dictionary
    embedded_chunks = []

    for chunk, embedding in zip(chunks, embeddings):

        embedded_chunks.append({
            "id": chunk["id"],
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "embedding": embedding   # the new 384-dimensional vector
        })

    return embedded_chunks


def generate_query_embedding(query):
    """
    Convert a user's question into an embedding.

    Uses the same model as document embeddings so that the query vector
    and document vectors are comparable in the same vector space.
    Returns a plain Python list (required by ChromaDB's query API).
    """

    embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # ChromaDB expects a Python list, not a NumPy array
    return embedding.tolist()
