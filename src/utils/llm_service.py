import os

from dotenv import load_dotenv
from google import genai


load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"


def generate_answer(question, retrieved_chunks, keywords):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key not found in .env file.")

    client = genai.Client(api_key=api_key)

    # Prepare context from retrieved PDF chunks
    context = ""

    for chunk in retrieved_chunks:

        context += (
            f"\nSource: Page {chunk['page_number']}\n"
            f"{chunk['text']}\n"
        )

    keyword_text = ", ".join(
        keyword for keyword, score in keywords
    )
        
    prompt = f"""
    
You are DoubtGraph, an academic learning assistant.

Answer the student's question using ONLY the supplied PDF context.

Student Question:
{question}

PDF Context:
{context}

Important Keywords Extracted from PDF:
{keyword_text}

Provide your response in the following format:

1. SIMPLE EXPLANATION
Explain the concept as if teaching a beginner who is
learning it for the first time.

- Use simple, everyday language.
- Explain the main idea step by step.
- Use short sentences.
- Retain essential technical terminology and explain
  each term in simple words.
- Avoid complex mathematical equations unless necessary.
- Use a small example when helpful.

2. TECHNICAL EXPLANATION
Provide a detailed academic explanation based on the PDF.

- Preserve important technical terminology.
- Include relevant mathematical equations and notation.
- Explain the working process step by step.
- Maintain technical accuracy.

3. IMPORTANT KEYWORDS
List the important technical terms used in your answer.

4. SOURCES
Mention the PDF page numbers supporting your answer.

Rules:
- Do not invent information absent from the PDF.
- If the PDF does not contain enough information, say so.
- Preserve the original meaning of technical concepts.
- Do not confuse similar technical terms.
- Preserve relevant technical keywords provided in the extracted keyword list.
- Do not force irrelevant keywords into the explanation.
"""

    try:
        response = client.models.generate_content(
         model=MODEL_NAME,
         contents=prompt
        )

        return response.text

    except Exception as error:

        print("Gemini API Error:", repr(error))

        return (
        "Gemini is temporarily unavailable due to high demand. "
        "Your PDF retrieval worked successfully. Please try again later."
    )    