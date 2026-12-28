def create_chunks(extracted_pages, chunk_size=150, overlap=30):

    chunks = []

    for page in extracted_pages:

        words = page["text"].split()
        page_number = page["page_number"]

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_words = words[start:end]

            chunk_text = " ".join(chunk_words)

            if chunk_text.strip():

                chunks.append({
                    "text": chunk_text,
                    "page_number": page_number
                })

            if end >= len(words):
                break

            start += chunk_size - overlap

    return chunks