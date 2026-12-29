from collections import Counter
import math
import re

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "doing", "done", "during", "each", "either",
    "for", "from", "had", "has", "have", "having", "he", "her", "here", "him",
    "his", "how", "if", "in", "into", "is", "it", "its", "itself", "just",
    "may", "might", "more", "most", "must", "neither", "no", "nor", "not",
    "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
    "out", "over", "own", "same", "shall", "she", "should", "so", "some",
    "such", "than", "that", "the", "their", "theirs", "them", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "until",
    "up", "upon", "us", "use", "used", "using", "very", "was", "we", "were",
    "what", "when", "where", "which", "while", "who", "whom", "why", "will",
    "with", "within", "without", "would", "your", "yours",
    # Determiners/pronouns and generic meta words
    "another", "any", "both", "few", "many", "several", "whose",
    "also", "based", "chapter", "example", "figure", "section", "table",
    "type", "types", "kind", "kinds", "way", "ways", "part", "parts",
    "model", "models", "state", "states", "system", "systems",
}

LEADING_NOISE_WORDS = {
    "cannot", "cant", "couldnt", "wouldnt", "shouldnt", "wont",
    "immediately", "directly", "already", "often", "usually", "always",
    "never", "again", "later", "before", "after", "during", "another",
}

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-+/]{1,}")
SPLIT_RE = re.compile(r"[^A-Za-z0-9\-+/]+")


def _normalize_token(tok: str) -> str:
    t = tok.lower().strip("-+/")
    if len(t) > 4:
        if t.endswith(("ches", "shes", "xes", "zes")):
            t = t[:-2]
        elif t.endswith("ies") and len(t) > 5:
            t = t[:-3] + "y"
        elif t.endswith("s") and not t.endswith(("ss", "us", "is")):
            t = t[:-1]
    return t


def _candidate_phrases(text: str, max_len: int = 3) -> list[str]:
    phrases = []
    clauses = re.split(r"[.!?;:\n\r()\[\]{}]+", text)
    for clause in clauses:
        raw_tokens = [w for w in SPLIT_RE.split(clause) if w]
        cleaned = []
        for w in raw_tokens:
            if not TOKEN_RE.fullmatch(w):
                cleaned.append(None)
                continue
            norm = _normalize_token(w)
            if len(norm) < 2 or norm in STOPWORDS:
                cleaned.append(None)
            else:
                cleaned.append(norm)

        n = len(cleaned)
        for i in range(n):
            if cleaned[i] is None:
                continue
            for length in range(1, max_len + 1):
                if i + length > n:
                    break
                window = cleaned[i : i + length]
                if any(x is None for x in window):
                    break
                if window[0] in LEADING_NOISE_WORDS or window[-1] in LEADING_NOISE_WORDS:
                    continue
                phrases.append(" ".join(window))
    return phrases


def extract_keywords(chunks, top_k: int = 20) -> list[tuple[str, float]]:
    docs = []
    for chunk in chunks or []:
        text = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
        if text.strip():
            docs.append(text)

    if not docs:
        return []

    num_docs = len(docs)
    term_tf = Counter()
    doc_freq = Counter()
    acronym_hits = Counter()

    for doc in docs:
        phrases = _candidate_phrases(doc, max_len=3)
        for phrase, cnt in Counter(phrases).items():
            term_tf[phrase] += cnt
            doc_freq[phrase] += 1
        for acr in re.findall(r"\b[A-Z]{2,6}\b", doc):
            acronym_hits[_normalize_token(acr)] += 1

    raw_scores: dict[str, float] = {}
    for phrase, tf in term_tf.items():
        words = phrase.split()
        if tf < 2 and len(words) == 1 and acronym_hits[phrase] == 0:
            continue
        df = doc_freq[phrase]
        idf = math.log((1.0 + num_docs) / (1.0 + df)) + 1.0
        length_bonus = 1.0 + 0.35 * (len(words) - 1)
        acronym_bonus = 1.25 if acronym_hits[phrase] > 0 else 1.0
        ubiquity_penalty = 0.55 if (len(words) == 1 and df / num_docs > 0.8) else 1.0
        raw_scores[phrase] = tf * idf * length_bonus * acronym_bonus * ubiquity_penalty

    by_token_set: dict[frozenset[str], tuple[str, float]] = {}
    for phrase, score in sorted(raw_scores.items(), key=lambda kv: kv[1], reverse=True):
        tokens = frozenset(phrase.split())
        if tokens not in by_token_set:
            by_token_set[tokens] = (phrase, score)

    candidates = sorted(by_token_set.values(), key=lambda kv: kv[1], reverse=True)
    kept: list[tuple[str, float]] = []

    for phrase, score in candidates:
        p_tokens = set(phrase.split())
        if any(
            p_tokens.issubset(set(k_phrase.split())) and k_score >= score * 0.7
            for k_phrase, k_score in kept
        ):
            continue
        kept.append((phrase, round(score, 4)))
        if len(kept) >= top_k:
            break

    return kept
