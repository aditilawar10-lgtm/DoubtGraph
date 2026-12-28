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

    try:
        for page_index in range(doc.page_count):

            page = doc.load_page(page_index)

            page_number = page_index + 1

            text = page.get_text("text", sort=True)

            if not isinstance(text, str):
                raise TypeError("PDF text extraction did not return a string.")

            extracted_pages.append({
                "page_number": page_number,
                "text": text.strip()
            })

    finally:
        doc.close()

    return extracted_pages