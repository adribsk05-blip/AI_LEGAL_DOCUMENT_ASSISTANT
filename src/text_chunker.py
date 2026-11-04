def chunk_documents(documents, chunk_size=400, overlap=80):
    """
    Split extracted PDF documents into smaller chunks.

    Each chunk retains:
    - Source document
    - Starting page
    - Ending page
    - Chunk ID
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be >= 0 and < chunk size.")

    chunks = []

    # Process each PDF separately.
    sources = {}

    for document in documents:
        source = document["metadata"]["source"]

        sources.setdefault(source, []).append(document)

    chunk_id = 0

    for source, pages in sources.items():

        # Combine words while remembering their page numbers.
        words_with_pages = []

        for page in pages:
            words = page["text"].split()
            page_number = page["metadata"]["page"]

            for word in words:
                words_with_pages.append(
                    (word, page_number)
                )

        start = 0

        while start < len(words_with_pages):

            end = min(start + chunk_size, len(words_with_pages))

            selected_words = words_with_pages[start:end]

            chunk_text = " ".join(
                word for word, page in selected_words
            )

            page_numbers = sorted({
                page for word, page in selected_words
            })

            chunk_id += 1

            chunks.append({
                "id": f"chunk_{chunk_id}",
                "text": chunk_text,
                "metadata": {
                    "source": source,
                    "page_start": page_numbers[0],
                    "page_end": page_numbers[-1]
                }
            })

            # Move forward while retaining overlapping words.
            if end == len(words_with_pages):
                break

            start = end - overlap

    return chunks