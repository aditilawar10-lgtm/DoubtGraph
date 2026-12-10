import pymupdf


def extract_text_from_pdf(pdf_path):

    """
    Extract text from each page of a PDF.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        A list containing page numbers and extracted text.
    """

    extracted_pages = []

    doc = pymupdf.open(pdf_path)

    for page_number, page in enumerate(doc, start=1):

        text = page.get_text("text")

        extracted_pages.append({
            "page_number": page_number,
            "text": text.strip()
        })

    doc.close()

    return extracted_pages