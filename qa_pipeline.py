from src.retriever import retrieve_documents
from src.generator import generate_answer


print("=== AI LEGAL DOCUMENT ASSISTANT ===")
print("Ask questions about Indian legal documents.")
print("Type 'exit' to quit.\n")

# Keep the assistant running until the user types "exit"
while True:

    query = input("Your question: ").strip()

    # Exit condition
    if query.lower() == "exit":
        break

    # Skip empty input
    if not query:
        continue

    # -------------------------------------------------------------------------
    # STEP 1: Retrieve — find the most relevant document chunks from ChromaDB
    # -------------------------------------------------------------------------
    print("\nSearching documents...")

    # retrieve_documents converts the query to an embedding and finds
    # the top 3 closest chunks using cosine similarity
    retrieved_chunks = retrieve_documents(query, top_k=3)

    if not retrieved_chunks:
        print("No relevant documents found.\n")
        continue

    # Show which chunks were retrieved so we can see what the LLM will read.
    # This is useful for learning — it makes the RAG pipeline transparent.
    print(f"Found {len(retrieved_chunks)} relevant chunks:")

    # for i, chunk in enumerate(retrieved_chunks, start=1):
    #     source = chunk["metadata"]["source"]
    #     page_start = chunk["metadata"]["page_start"]
    #     page_end = chunk["metadata"]["page_end"]
    #     # Distance is the cosine distance: closer to 0 = more similar
    #     distance = round(chunk["distance"], 4)
    #     print(f"  {i}. {source} (pages {page_start}-{page_end}) — distance: {distance}")

    # -------------------------------------------------------------------------
    # STEP 2: Generate — pass the chunks + question to Gemini for an answer
    # -------------------------------------------------------------------------
    print("\nGenerating answer...\n")

    # generate_answer builds the prompt and calls the Gemini API
    answer = generate_answer(query, retrieved_chunks)

    # Print the final answer
    print("=" * 60)
    print("ANSWER:")
    print(answer)
    print("=" * 60)
    print()
