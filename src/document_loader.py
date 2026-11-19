import pymupdf
from pathlib import Path


# Directory where all PDF files are stored
DOCUMENTS_DIR = Path("data/documents")


def load_single_pdf(pdf_path):
    """
    Open a single PDF file and extract text from each page.

    Returns a list of page dictionaries, each containing:
    - text: the raw text content of the page
    - metadata: source filename, page number, and total pages
    """

    documents = []

    try:
        # Open the PDF using PyMuPDF
        with pymupdf.open(pdf_path) as pdf:

            print(f"Loading: {pdf_path.name}")

            total_pages = len(pdf)

            # Iterate through every page in the PDF
            for page_number, page in enumerate(pdf, start=1):

                # Extract text as plain text, with text sorted top-to-bottom
                text = page.get_text("text", sort=True).strip()

                # Skip pages that have no extractable text (e.g. scanned images)
                if not text:
                    print(f"Warning: Empty page {page_number}")
                    continue

                # Store the page text along with metadata for traceability
                document = {
                    "text": text,
                    "metadata": {
                        "source": pdf_path.name,   # which PDF this came from
                        "page": page_number,        # page number in that PDF
                        "total_pages": total_pages  # total pages in the PDF
                    }
                }

                documents.append(document)

    except Exception as error:
        print(f"Error loading {pdf_path.name}: {error}")

    return documents


def load_all_documents():
    """
    Load all PDF files from the documents directory.

    Scans DOCUMENTS_DIR for .pdf files, loads each one,
    and returns a combined list of all extracted pages.
    """

    all_documents = []

    # Find all PDF files in the documents directory, sorted alphabetically
    pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF documents found!")
        return all_documents

    # Load each PDF and add its pages to the combined list
    for pdf_path in pdf_files:

        documents = load_single_pdf(pdf_path)

        all_documents.extend(documents)

        print(f"Extracted {len(documents)} pages.")

    print("\nTotal pages extracted:", len(all_documents))

    return all_documents
