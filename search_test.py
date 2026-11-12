from src.retriever import retrieve_documents


print("=== LEGAL DOCUMENT SEMANTIC SEARCH ===")

while True:

    query = input("\nAsk a legal question (or type exit): ").strip()

    if query.lower() == "exit":
        break

    # Retrieve top 3 matching chunks
    results = retrieve_documents(
        query=query,
        top_k=3
    )

    print("\n=== SEARCH RESULTS ===")

    if not results:
        print("No relevant documents found.")
        continue

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")

        print("Chunk ID:", result["id"])

        print("Source:", result["metadata"]["source"])

        print(
            "Pages:",
            result["metadata"]["page_start"],
            "-",
            result["metadata"]["page_end"]
        )

        print("Cosine distance:", round(result["distance"], 4))

        print("\nRetrieved text:")
        print(result["text"][:700])

        print("-" * 60)