from src.retriever import retrieve_documents
from src.generator import generate_answer


print("=== AI LEGAL DOCUMENT ASSISTANT ===")
print("Ask questions about Indian legal documents.")
print("Type 'exit' to quit.\n")

while True:

    query = input("Your question: ").strip()

    if query.lower() == "exit":
        break

    if not query:
        continue

    # STEP 1: Retrieve relevant chunks from the vector database
    print("\nSearching documents...")

    retrieved_chunks = retrieve_documents(query, top_k=3)

    if not retrieved_chunks:
        print("No relevant documents found.\n")
        continue

    # STEP 2: Show which chunks were retrieved (so the student can see what
    # the LLM is working with)
    print(f"Found {len(retrieved_chunks)} relevant chunks:")


    """ for i, chunk in enumerate(retrieved_chunks, start=1):
        source = chunk["metadata"]["source"]
        page_start = chunk["metadata"]["page_start"]
        page_end = chunk["metadata"]["page_end"]
        distance = round(chunk["distance"], 4)
        print(f"  {i}. {source} (pages {page_start}-{page_end}) — distance: {distance}") """

    # STEP 3: Generate an answer using Gemini
    print("\nGenerating answer...\n")

    answer = generate_answer(query, retrieved_chunks)

    print("=" * 60)
    print("ANSWER:")
    print(answer)
    print("=" * 60)
    print()