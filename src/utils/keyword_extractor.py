import re
from functools import lru_cache
from typing import Any, cast

from keybert import KeyBERT

from src.utils.embedding_model import load_embedding_model


@lru_cache(maxsize=1)
def load_keyword_model():
    embedding_model = load_embedding_model()
    return KeyBERT(model=cast(Any, embedding_model))


def preprocess_text(text):

    # Fix words split across PDF line breaks
    text = re.sub(r"(\w+)-\s+(\w+)", r"\1\2", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def clean_phrase(phrase):

    words = phrase.lower().strip().split()

    # Remove generic words from phrase boundaries
    removable_words = {
        "new",
        "following",
        "using",
        "based",
        "important",
        "example",
        "result",
        "later",
        "makes",
        "commonly",
        "employed",
        "requires",
        "perform",
        "calculate",
    }

    while words and words[0] in removable_words:
        words.pop(0)

    while words and words[-1] in removable_words:
        words.pop()

    # Remove generic sentence-context prefixes
    while len(words) > 1 and words[0] == "table":
        words.pop(0)

    if not words:
        return ""

    return " ".join(words)


def extract_keywords(retrieved_chunks, top_n=10):

    text = " ".join(
        chunk["text"] for chunk in retrieved_chunks
    )

    text = preprocess_text(text)

    candidates = cast(
        list[tuple[str, float]],
        load_keyword_model().extract_keywords(
            text,
            keyphrase_ngram_range=(1, 3),
            stop_words="english",
            top_n=top_n * 8,
            use_mmr=True,
            diversity=0.2
        )
    )

    selected = []
    seen = set()

    for phrase, score in candidates:

        phrase = clean_phrase(phrase)

        if not phrase:
            continue

        words = phrase.split()

        if len(words) > 3:
            continue

        if any(len(word) < 2 for word in words):
            continue

        # Confirm that the cleaned phrase occurs in the PDF text
        pattern = (
            r"(?<!\w)"
            + r"[\s-]+".join(map(re.escape, words))
            + r"(?!\w)"
        )

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if not match:
            continue

        normalized = phrase.lower()

        if normalized in seen:
            continue

        seen.add(normalized)

        selected.append((
            match.group().strip(),
            float(score)
        ))

        if len(selected) >= top_n:
            break

    return selected