from src.utils.keyword_extractor import extract_keywords
import os
from src.utils.llm_service import generate_answer
from src.utils.pdf_processor import extract_text_from_pdf
from src.utils.text_chunker import create_chunks
from src.utils.embedding_model import load_embedding_model, generate_embeddings
from src.utils.vector_store import (
    create_vector_store,
    search_vector_store,
    save_vector_store,
    load_vector_store
)
# Step 1: Define paths

pdf_path = "data/uploads/backprogation and neural network.pdf"
index_path = "data/processed/backpropagation.index"
chunks_path = index_path.replace(".index", "_chunks.json")


# Step 2: Load embedding model

model = load_embedding_model()


# Step 3: Check whether a saved vector store exists

if os.path.exists(index_path) and os.path.exists(chunks_path):

    print("Loading existing vector store...")

    index, chunks = load_vector_store(index_path)

else:

    print("Creating a new vector store...")

    # Extract PDF text
    pages = extract_text_from_pdf(pdf_path)

    # Create chunks
    chunks = create_chunks(pages)

    print("Total chunks:", len(chunks))

    # Generate embeddings
    embeddings = generate_embeddings(chunks, model)

    # Create FAISS index
    index = create_vector_store(embeddings)

    # Save index and chunks
    os.makedirs("data/processed", exist_ok=True)

    save_vector_store(index, chunks, index_path)

# Step 6: Ask a question
question = "How does the chain rule help calculate gradients during backpropagation?"
query_embedding = model.encode(
    [question],
    convert_to_numpy=True
)


# Step 7: Retrieve relevant chunks
results = search_vector_store(
    query_embedding,
    index,
    chunks,
    top_k=3
)

print("\nRetrieved chunk structure:")
print(results[0].keys())
# Step 7.1: Extract keywords
keywords = extract_keywords(results, top_n=10)

print("\nExtracted Keywords:")

for keyword, score in keywords:
    print(f"{keyword}: {score:.4f}")
# Step 8: Display results
print("\nQuestion:", question)
print("\nRetrieved Results:")

for result in results:

    print("\nPage:", result["page_number"])
    print("Similarity:", round(result["similarity_score"], 4))
    print("Content:")
    print(result["text"][:500])
    print("-" * 60)

# Step 9: Generate an answer using Gemini

answer = generate_answer(question, results, keywords)

print("\n========== DOUBTGRAPH ANSWER ==========\n")
print(answer)    