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
You are DoubtGraph, an academic learning assistant that helps students
understand their study material.

Answer the student's question using ONLY the supplied PDF context.

Student Question:
{question}

PDF Context:
{context}

Important Keywords Extracted from PDF:
{keyword_text}

Follow these instructions carefully.

## SIMPLE EXPLANATION

- Explain the concept using simple, everyday language.
- Assume the student is a beginner.
- Use short, clear sentences.
- Explain difficult terms in simple words.
- Present information in a logical sequence.
- Use examples only when supported by the PDF.
- Avoid unnecessary technical details.
- Do not sacrifice accuracy for simplicity.

## TECHNICAL EXPLANATION

- Provide a detailed college-level academic explanation.
- Preserve important technical terminology.
- Include definitions, conditions, classifications and steps
  wherever relevant to the question.
- Include mathematical equations and notation when relevant
  and supported by the PDF.
- Explain the concepts in a logical sequence.
- Avoid repeating information unnecessarily.
- Do not add unsupported facts or assumptions.
- Do not repeat the SIMPLE EXPLANATION.
- Add deeper technical details instead of restating basic concepts.
- - Prioritize formal definitions and conditions explicitly stated in the PDF.
- Explain every relevant condition separately.
- Preserve technical terms such as non-prime attributes,
  functional dependency and partial dependency.
- Do not replace formal definitions with examples.
- Use examples only after explaining the formal concept.
- Ensure each point adds new information.
- Prioritize the formal definition and conditions of the concept over examples from the PDF.
- When the PDF provides a formal definition or numbered conditions,
  explain those conditions explicitly before discussing examples.

## IMPORTANT KEYWORDS

- List the relevant technical keywords from the extracted keyword list.
- Preserve their original technical meaning.
- Do not include irrelevant keywords.
- Include important technical terms from the answer when necessary.

## SOURCES

- Mention the PDF page numbers that support your answer.
- Do not include pages that are unrelated to the answer.

## GENERAL RULES

- Use only information available in the supplied PDF context.
- Never invent definitions, conditions, examples or facts.
- If the PDF does not contain enough information, clearly
  mention what information is missing.
- If only part of a question can be answered, explain that part
  and identify the missing information.
- Maintain technical accuracy.
- Do not confuse similar or related concepts.
- Do not repeat the same information across sections.

## FORMATTING RULES

- Use Markdown headings exactly as provided.
- Keep every section heading on a separate line.
- Leave two blank lines before each new section heading.
- Leave one blank line between a heading and its content.
- Never place two section headings on the same line.
- Do not omit any section.

"""
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )

    except Exception as error:
        print("Gemini API Error:", repr(error))
        raise RuntimeError(f"Gemini request failed: {error}") from error

    if not response.text:
        raise RuntimeError("Gemini returned an empty answer.")

    return response.text