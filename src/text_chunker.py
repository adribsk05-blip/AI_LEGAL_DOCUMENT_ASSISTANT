def chunk_documents(documents, chunk_size=400, overlap=80):
    """
    Split extracted PDF documents into smaller overlapping chunks.

    Why chunk?
    Embedding models have a token limit — you can't embed an entire document
    at once. Chunking breaks text into pieces small enough to embed, while
    overlap ensures that sentences at chunk boundaries aren't cut off and lost.

    Each chunk retains:
    - Source document name
    - Starting and ending page numbers
    - A unique chunk ID
    """

    # Validate parameters
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be >= 0 and < chunk size.")

    chunks = []

    # Group pages by their source document.
    # We chunk each PDF separately so chunks don't cross document boundaries.
    sources = {}

    for document in documents:
        source = document["metadata"]["source"]

        # setdefault creates an empty list for new keys automatically
        sources.setdefault(source, []).append(document)

    chunk_id = 0

    for source, pages in sources.items():

        # Flatten all words across all pages into a single list,
        # but remember which page each word came from.
        # This lets us track page ranges for each chunk.
        words_with_pages = []

        for page in pages:
            words = page["text"].split()
            page_number = page["metadata"]["page"]

            # Pair each word with its page number
            for word in words:
                words_with_pages.append(
                    (word, page_number)
                )

        # Slide a window of size chunk_size over the word list.
        # After each chunk, step forward by (chunk_size - overlap)
        # so the next chunk re-uses the last `overlap` words.
        start = 0

        while start < len(words_with_pages):

            end = min(start + chunk_size, len(words_with_pages))

            # Grab the words in this window
            selected_words = words_with_pages[start:end]

            # Reconstruct the chunk text from the word list
            chunk_text = " ".join(
                word for word, page in selected_words
            )

            # Find which pages this chunk spans
            page_numbers = sorted({
                page for word, page in selected_words
            })

            chunk_id += 1

            # Build the chunk dictionary with its text and metadata
            chunks.append({
                "id": f"chunk_{chunk_id}",
                "text": chunk_text,
                "metadata": {
                    "source": source,
                    "page_start": page_numbers[0],   # first page in this chunk
                    "page_end": page_numbers[-1]      # last page in this chunk
                }
            })

            # If we've reached the end of the word list, stop
            if end == len(words_with_pages):
                break

            # Step forward, keeping `overlap` words from the end of this chunk
            start = end - overlap

    return chunks
