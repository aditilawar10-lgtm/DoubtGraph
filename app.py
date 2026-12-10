import os
import streamlit as st

from src.utils.pdf_processor import extract_text_from_pdf
from src.utils.text_chunker import create_chunks
from src.utils.embedding_model import (
    load_embedding_model,
    generate_embeddings
)
from src.utils.vector_store import (
    create_vector_store,
    search_vector_store
)
from src.utils.llm_service import generate_answer
from src.utils.keyword_extractor import extract_keywords


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="DoubtGraph",
    page_icon="📚",
    layout="wide"
)

st.title("📚 DoubtGraph")

st.subheader("Your AI-powered academic learning assistant")

st.write(
    "Understand difficult concepts without losing "
    "important technical terminology."
)

st.divider()


# -----------------------------------
# PDF UPLOAD
# -----------------------------------

st.header("Upload Your Study Material")

uploaded_file = st.file_uploader(
    "Upload your academic PDF",
    type=["pdf"]
)


# -----------------------------------
# PROCESS PDF
# -----------------------------------

if uploaded_file is not None:

    if st.button("Process PDF"):

        with st.spinner("Processing your PDF..."):

            try:

                os.makedirs("data/uploads", exist_ok=True)

                pdf_path = os.path.join(
                    "data/uploads",
                    uploaded_file.name
                )

                with open(pdf_path, "wb") as file:
                    file.write(uploaded_file.getbuffer())

                # Extract PDF text
                pages = extract_text_from_pdf(pdf_path)

                # Create chunks
                chunks = create_chunks(pages)

                if not chunks:
                    st.error("No readable text found in this PDF.")
                    st.stop()

                # Load embedding model
                model = load_embedding_model()

                # Generate embeddings
                embeddings = generate_embeddings(chunks, model)

                # Create FAISS index
                index = create_vector_store(embeddings)

                # Store processed information in session
                st.session_state["index"] = index
                st.session_state["chunks"] = chunks
                st.session_state["model"] = model
                st.session_state["pdf_name"] = uploaded_file.name

                st.success("PDF processed successfully!")

                st.write(f"Total pages: {len(pages)}")
                st.write(f"Total text chunks: {len(chunks)}")

            except Exception as error:

                st.error(f"PDF processing failed: {error}")


# -----------------------------------
# QUESTION ANSWERING
# -----------------------------------

if "index" in st.session_state:

    st.divider()

    st.header("Ask Your Question")

    question = st.text_input(
        "Enter your academic question"
    )

    if st.button("Get Answer"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            with st.spinner("Finding relevant information..."):

                try:

                    model = st.session_state["model"]
                    index = st.session_state["index"]
                    chunks = st.session_state["chunks"]

                    # Generate question embedding
                    query_embedding = model.encode(
                        [question],
                        convert_to_numpy=True
                    )

                    # Retrieve relevant chunks
                    results = search_vector_store(
                        query_embedding,
                        index,
                        chunks,
                        top_k=3
                    )

                    # Extract keywords
                    keywords = extract_keywords(
                        results,
                        top_n=10
                    )

                    # Generate answer
                    answer = generate_answer(
                        question,
                        results,
                        keywords
                    )

                    st.divider()

                    st.subheader("DoubtGraph Answer")

                    st.markdown(answer)

                except Exception as error:

                    st.error(f"Unable to generate answer: {error}")