# 📚 DoubtGraph – AI-Powered Academic Learning Assistant

Understand complex academic concepts through simple explanations while preserving important technical terminology.

## 📌 Project Overview

DoubtGraph is an AI-powered academic learning assistant that helps students understand concepts from their study materials.

Users can upload academic PDF documents and ask questions related to their content. DoubtGraph retrieves relevant information from the uploaded document and generates two levels of explanation:

- **Simple Explanation:** Understand concepts in easy-to-follow language.
- **Technical Explanation:** Explore concepts using appropriate technical terminology and academic details.

It also extracts important keywords and generates a concept graph to show relationships between concepts appearing together in the retrieved content.

## 🎯 Problem Statement

Students often find it difficult to understand complex academic topics from lengthy study materials.

Simplified explanations can sometimes remove important technical terminology required for examinations and deeper understanding.

DoubtGraph aims to address this problem by combining easy-to-understand explanations with technically accurate academic content.

## ✨ Key Features

- **PDF Processing:** Upload academic PDF documents and extract their text.
- **Intelligent Text Retrieval:** Find relevant passages using semantic similarity.
- **Simple Explanations:** Understand difficult concepts in beginner-friendly language.
- **Technical Explanations:** Retain important definitions, conditions and technical terminology.
- **Keyword Extraction:** Identify important concepts using KeyBERT.
- **Concept Graph:** Visualize keyword co-occurrence relationships.
- **Source References:** Identify the pages used to generate an answer.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | User interface |
| PyMuPDF | PDF text extraction |
| Sentence Transformers | Text embeddings |
| FAISS | Vector storage and similarity search |
| NumPy | Numerical operations |
| KeyBERT | Keyword extraction |
| Google Gemini API | AI-powered answer generation |
| Streamlit Graphviz Chart | Concept graph visualization |

## ⚙️ How It Works

DoubtGraph follows a Retrieval-Augmented Generation (RAG) workflow.

1. **PDF Upload:** The user uploads an academic PDF.
2. **Text Extraction:** PyMuPDF extracts text from the document.
3. **Text Chunking:** Extracted text is divided into smaller overlapping chunks.
4. **Embedding Generation:** Sentence Transformers converts text chunks into numerical embeddings.
5. **Vector Indexing:** FAISS stores the embeddings for similarity-based retrieval.
6. **Question Processing:** The user's question is converted into an embedding.
7. **Information Retrieval:** FAISS retrieves the most relevant passages using cosine similarity.
8. **Keyword Extraction:** KeyBERT identifies important keywords from the retrieved passages.
9. **Answer Generation:** Google Gemini generates simple and technical explanations using the retrieved context.
10. **Concept Graph:** A graph is generated using keyword co-occurrence within sentences.

## 📂 Project Structure

```text
DoubtGraph/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── processed/
│   └── uploads/
│
├── src/
│   └── utils/
│       ├── concept_graph.py
│       ├── embedding_model.py
│       ├── keyword_extractor.py
│       ├── llm_service.py
│       ├── pdf_processor.py
│       ├── text_chunker.py
│       └── vector_store.py
│
├── test_gemini.py
└── test_retrieval.py
```

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/aditilawar10-lgtm/DoubtGraph.git
```

### 2. Navigate to the Project Directory

```bash
cd DoubtGraph
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## 🔑 Environment Variables

DoubtGraph requires a Google Gemini API key.

Create a `.env` file in the project's root directory:

```env
GEMINI_API_KEY=your_api_key_here
```

Replace the placeholder with your actual API key.

**Important:** Never upload your `.env` file or expose your API key publicly.

## ▶️ Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

1. Upload an academic PDF.
2. Click **Process PDF**.
3. Enter a question related to the uploaded material.
4. Click **Get Answer**.
5. Explore the simple explanation, technical explanation, important keywords and concept graph.

## 🔮 Future Improvements

- Improve the user interface and overall user experience.
- Enhance concept extraction and graph relationships.
- Improve retrieval accuracy across different academic subjects.
- Add support for additional document formats.
- Introduce more personalized learning features.

## 👩‍💻 Author

**Aaditi Lawar**

GitHub: [aditilawar10-lgtm](https://github.com/aditilawar10-lgtm)

---

*DoubtGraph – Making academic learning easier without losing technical depth.*