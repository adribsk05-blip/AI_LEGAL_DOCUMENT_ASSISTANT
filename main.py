from src.document_loader import load_all_documents


print("=== AI LEGAL DOCUMENT ASSISTANT ===")

documents = load_all_documents()

print("\nDocument loading completed!")

print("Total pages extracted:", len(documents))

print("\nSample extracted content:\n")

if documents:

    first_document = documents[0]

    print("Source:", first_document["metadata"]["source"])
    print("Page:", first_document["metadata"]["page"])

    print("\nExtracted Text:")
    print(first_document["text"][:1000])

else:
    print("No text extracted from PDFs.")