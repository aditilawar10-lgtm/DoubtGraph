from keybert import KeyBERT
from functools import lru_cache


@lru_cache(maxsize=1)
def load_keyword_model():
    return KeyBERT(
        model="sentence-transformers/all-MiniLM-L6-v2"
    )


def extract_keywords(retrieved_chunks, top_n=10):
    model = load_keyword_model()

    text = " ".join(
        chunk["text"] for chunk in retrieved_chunks
    )

    keywords = model.extract_keywords(
        text,
        keyphrase_ngram_range=(1, 1),
        stop_words=[
                    "backpropa"
                 ],
        top_n=top_n * 2,
        use_mmr=True,
        diversity=0.3
    )

    cleaned_keywords = []
    seen = set()

    for keyword, score in keywords:
        keyword = str(keyword).strip().lower()

        if keyword in seen:
            continue

        words = keyword.split()

        if len(words) != len(set(words)):
            continue

        seen.add(keyword)
        cleaned_keywords.append((keyword, score))

        if len(cleaned_keywords) == top_n:
            break

    return cleaned_keywords