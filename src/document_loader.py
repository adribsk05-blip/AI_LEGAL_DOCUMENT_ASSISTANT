import fitz
from pathlib import Path


# Location of our PDF documents
DOCUMENTS_DIR = Path("data/documents")


def load_single_pdf(pdf_path):
    """
    Extract text from a single PDF.
    Each page is stored separately with metadata.
    """

    documents = []

    try:
        pdf = fitz.open(pdf_path)

        print(f"Loading: {pdf_path.name}")

        for page_number, page in enumerate(pdf, start=1):

            # Extract text from the current page
            text = page.get_text("text", sort=True)

            text = text.strip()

            # Skip pages without extractable text
            if not text:
                print(f"Warning: Empty page {page_number}")
                continue

            # Store text along with metadata
            document = {
                "text": text,
                "metadata": {
                    "source": pdf_path.name,
                    "page": page_number,
                    "total_pages": len(pdf)
                }
            }

            documents.append(document)

        pdf.close()

    except Exception as error:
        print(f"Error loading {pdf_path.name}: {error}")

    return documents


def load_all_documents():

    all_documents = []

    pdf_files = list(DOCUMENTS_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF documents found!")
        return all_documents

    for pdf_path in pdf_files:

        documents = load_single_pdf(pdf_path)

        all_documents.extend(documents)

    return all_documents