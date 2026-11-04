import pymupdf
from pathlib import Path


DOCUMENTS_DIR = Path("data/documents")


def load_single_pdf(pdf_path):

    documents = []

    try:
        with pymupdf.open(pdf_path) as pdf:

            print(f"Loading: {pdf_path.name}")

            total_pages = len(pdf)

            for page_number, page in enumerate(pdf, start=1):

                text = page.get_text("text", sort=True).strip()

                if not text:
                    print(f"Warning: Empty page {page_number}")
                    continue

                document = {
                    "text": text,
                    "metadata": {
                        "source": pdf_path.name,
                        "page": page_number,
                        "total_pages": total_pages
                    }
                }

                documents.append(document)

    except Exception as error:
        print(f"Error loading {pdf_path.name}: {error}")

    return documents


def load_all_documents():

    all_documents = []

    pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF documents found!")
        return all_documents

    for pdf_path in pdf_files:

        documents = load_single_pdf(pdf_path)

        all_documents.extend(documents)

        print(f"Extracted {len(documents)} pages.")

    print("\nTotal pages extracted:", len(all_documents))

    return all_documents