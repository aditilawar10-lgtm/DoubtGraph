import json
import faiss
import numpy as np


def create_vector_store(embeddings):

    embeddings = np.asarray(embeddings, dtype=np.float32)

    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(embeddings)

    # Create FAISS index
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    # Add embeddings to the index
    index.add(embeddings)

    return index


def search_vector_store(
    query_embedding,
    index,
    chunks,
    top_k=3,
    threshold=0.40
):

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    ).reshape(1, -1)

    # Normalize question embedding
    faiss.normalize_L2(query_embedding)

    # Retrieve more candidates before selecting final results
    candidate_k = min(max(top_k, 10), len(chunks))

    scores, indices = index.search(
        query_embedding,
        candidate_k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        # Reject irrelevant passages
        if score < threshold:
            continue

        current_text = chunks[idx]["text"].lower()
        current_words = set(current_text.split())

        # Check whether this passage is almost a duplicate
        is_duplicate = False

        for result in results:

            existing_words = set(result["text"].lower().split())

            if not current_words or not existing_words:
                continue

            common_words = current_words.intersection(existing_words)

            overlap = len(common_words) / min(
                len(current_words),
                len(existing_words)
            )

            if overlap >= 0.80:
                is_duplicate = True
                break

        if is_duplicate:
            continue

        results.append({
            "text": chunks[idx]["text"],
            "page_number": chunks[idx]["page_number"],
            "similarity_score": float(score)
        })

        if len(results) >= top_k:
            break

    return results


def save_vector_store(index, chunks, file_path):

    faiss.write_index(index, file_path)

    chunks_path = file_path.replace(".index", "_chunks.json")

    with open(chunks_path, "w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=4)

    print("Vector store and chunks saved successfully!")


def load_vector_store(file_path):

    index = faiss.read_index(file_path)

    chunks_path = file_path.replace(".index", "_chunks.json")

    with open(chunks_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print("Vector store and chunks loaded successfully!")

    return index, chunks