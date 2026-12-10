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


def search_vector_store(query_embedding, index, chunks, top_k=3):

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    ).reshape(1, -1)

    # Normalize question embedding
    faiss.normalize_L2(query_embedding)

    # Search for the most similar chunks
    scores, indices = index.search(
        query_embedding,
        min(top_k, len(chunks))
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "text": chunks[idx]["text"],
            "page_number": chunks[idx]["page_number"],
            "similarity_score": float(score)
        })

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