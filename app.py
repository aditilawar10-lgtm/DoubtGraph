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
from src.utils.concept_graph import build_concept_graph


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

# Forget the old PDF if the file was changed or removed
current_file = uploaded_file.file_id if uploaded_file else None

if st.session_state.get("file_id") != current_file:
    for key in [
        "file_id",
        "index",
        "chunks",
        "model",
        "pdf_name",
        "answer",
        "sources",
        "keywords"
    ]:
        st.session_state.pop(key, None)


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
                st.session_state["file_id"] = uploaded_file.file_id

                st.session_state.pop("answer", None)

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

    st.caption(
        f"Answering from: {st.session_state['pdf_name']}"
    )

    question = st.text_input(
        "Enter your academic question"
    )

    if st.button("Get Answer"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            st.session_state.pop("answer", None)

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

                    # Check whether relevant information was found
                    if not results:

                        st.warning(
                            "No relevant information found in the uploaded PDF. "
                            "Try asking a question related to your study material."
                        )

                        st.stop()

                    # Extract keywords (matches extract_keywords(chunks, top_k=...))
                    keywords = extract_keywords(
                        results,
                        top_k=15
                    )

                    # Generate answer
                    answer = generate_answer(
                        question,
                        results,
                        keywords
                    )

                    st.session_state["answer"] = answer
                    st.session_state["sources"] = results
                    st.session_state["keywords"] = keywords

                except Exception as error:

                    st.error(
                        f"Unable to generate answer: {error}"
                    )


    # -----------------------------------
    # DISPLAY ANSWER
    # -----------------------------------

    if "answer" in st.session_state:

        st.divider()

        st.subheader("DoubtGraph Answer")

        st.markdown(
            st.session_state["answer"]
        )

        sources = st.session_state["sources"]

        # -----------------------------------
        # CONCEPT GRAPH
        # -----------------------------------

        st.subheader("Concept Graph")

        st.caption(
            "Lines join terms that appear in the same sentence."
        )

        dot_graph = build_concept_graph(
            st.session_state.get("keywords", []),
            sources,
            max_nodes=12
        )

        if dot_graph == "graph { }":
            st.info(
                "Not enough co-occurring concepts in the top chunks to draw a graph."
            )
            kw_terms = [
                term for term, _ in st.session_state.get("keywords", [])
            ]
            if kw_terms:
                st.write("Extracted keywords:", ", ".join(kw_terms))
        else:
            st.graphviz_chart(dot_graph)
