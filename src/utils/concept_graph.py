from collections import Counter
from itertools import combinations
import json
import re


_GENERIC_STOP_TERMS = {
    "information", "data", "thing", "things", "stuff", "aspect", "aspects",
    "detail", "details", "overview", "summary", "concept", "concepts",
    "result", "results", "value", "values", "note", "notes", "item", "items",
}


def _tokens(text: str) -> list[str]:
    raw = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for tok in raw:
        if len(tok) > 4 and tok.endswith("ies"):
            tok = tok[:-3] + "y"
        elif len(tok) > 4 and tok.endswith(("ches", "shes", "xes", "zes")):
            tok = tok[:-2]
        elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


def _canonical_key(term: str) -> str:
    toks = _tokens(term)
    return " ".join(sorted(set(toks))) if toks else ""


def _raw_corpus(retrieved_chunks) -> str:
    parts = []
    for chunk in retrieved_chunks or []:
        text = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
        if text:
            parts.append(text)
    return "\n".join(parts)


def _split_sentences(retrieved_chunks) -> list[str]:
    sentences = []
    for chunk in retrieved_chunks or []:
        text = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
        if not text:
            continue
        for part in re.split(r"(?<=[.!?])\s+|\n+", text):
            cleaned = " ".join(part.lower().split())
            if len(cleaned) >= 8:
                sentences.append(cleaned)
    return sentences


def _extract_acronym_map(sentences: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    pattern = re.compile(
        r"\b([a-z][a-z0-9\-]*(?:\s+[a-z][a-z0-9\-]*){1,5})\s+\(([a-z0-9]{2,6})\)"
    )
    for sent in sentences:
        for phrase, acr in pattern.findall(sent):
            initials = "".join(w[0] for w in phrase.split() if w)
            if initials == acr and acr not in mapping:
                mapping[acr] = phrase
    return mapping


def _collapse_synonyms(scored_terms: dict[str, float], sentences: list[str]) -> dict[str, float]:
    acronym_map = _extract_acronym_map(sentences)
    groups: dict[str, tuple[str, float]] = {}

    by_canon: dict[str, str] = {}
    for term, score in sorted(scored_terms.items(), key=lambda kv: kv[1], reverse=True):
        key = _canonical_key(term)
        if not key:
            continue
        if key not in by_canon:
            by_canon[key] = term
            groups[term] = (term, score)
        else:
            rep = by_canon[key]
            _, rep_score = groups[rep]
            if score > rep_score:
                groups[rep] = (term, score)

    merged: dict[str, float] = {rep: score for rep, score in groups.values()}
    for short, long_form in acronym_map.items():
        if short in merged and long_form in merged:
            best_term = long_form if merged[long_form] >= merged[short] * 0.8 else short
            combined_score = max(merged[short], merged[long_form])
            loser = long_form if best_term == short else short
            merged[best_term] = combined_score
            merged.pop(loser, None)

    return merged


def _format_label(term: str, raw_corpus: str) -> str:
    formatted = []
    for w in term.split():
        upper = w.upper()
        if len(w) <= 5 and re.search(rf"(?<![A-Za-z0-9]){re.escape(upper)}(?![A-Za-z0-9])", raw_corpus):
            formatted.append(upper)
        else:
            formatted.append(w)
    return " ".join(formatted)


def _prune_subset_nodes(selected: list[str], edges: list[tuple[str, str, int]]) -> list[str]:
    token_sets = {t: set(t.split()) for t in selected}
    degree = Counter()
    for a, b, _ in edges:
        degree[a] += 1
        degree[b] += 1

    kept = []
    for term in selected:
        t_words = term.split()
        if len(t_words) == 1:
            is_covered = any(
                other != term
                and len(other.split()) > 1
                and token_sets[term].issubset(token_sets[other])
                for other in selected
            )
            if is_covered and degree[term] <= 2:
                continue
        kept.append(term)

    kept_set = set(kept)
    # Re-add any node needed to avoid orphaning remaining edges
    for a, b, _ in edges:
        if a in kept_set and b not in kept_set:
            kept.append(b)
            kept_set.add(b)
        elif b in kept_set and a not in kept_set:
            kept.append(a)
            kept_set.add(a)
    return kept


def build_concept_graph(keywords, retrieved_chunks, max_nodes: int = 12) -> str:
    """Build a domain-agnostic Graphviz concept graph from sentence co-occurrence."""
    if not keywords or not retrieved_chunks:
        return "graph { }"

    raw_corpus = _raw_corpus(retrieved_chunks)
    sentences = _split_sentences(retrieved_chunks)
    if not sentences:
        return "graph { }"

    raw_scores: dict[str, float] = {}
    for item in keywords or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        term = " ".join(str(item[0]).lower().split()).strip()
        if len(term) < 2 or term in _GENERIC_STOP_TERMS:
            continue
        try:
            score = float(item[1])
        except (TypeError, ValueError):
            score = 0.0
        if term not in raw_scores or score > raw_scores[term]:
            raw_scores[term] = score

    if not raw_scores:
        return "graph { }"

    candidates = _collapse_synonyms(raw_scores, sentences)

    patterns = {
        term: re.compile(rf"(?<!\w){re.escape(term)}(?!\w)")
        for term in candidates
    }

    term_sentence_freq = Counter()
    pair_counts = Counter()

    for sentence in sentences:
        matched = [term for term, pat in patterns.items() if pat.search(sentence)]
        if not matched:
            continue
        unique_matched = sorted(set(matched))
        for term in unique_matched:
            term_sentence_freq[term] += 1
        for left, right in combinations(unique_matched, 2):
            pair_counts[(left, right)] += 1

    active_terms = [t for t in candidates if term_sentence_freq[t] > 0]
    if len(active_terms) < 2:
        return "graph { }"

    degree_all = Counter()
    for (a, b), cnt in pair_counts.items():
        if cnt >= 1:
            degree_all[a] += 1
            degree_all[b] += 1

    hub_cutoff = max(3, int(len(active_terms) * 0.75))
    filtered_terms = [
        t for t in active_terms
        if not (len(t.split()) == 1 and degree_all[t] >= hub_cutoff and len(active_terms) > 4)
    ]
    if len(filtered_terms) >= 2:
        active_terms = filtered_terms

    strong_edges = [
        (a, b, cnt) for (a, b), cnt in pair_counts.items()
        if a in active_terms and b in active_terms and cnt >= 2
    ]
    edges = strong_edges if len(strong_edges) >= 3 else [
        (a, b, cnt) for (a, b), cnt in pair_counts.items()
        if a in active_terms and b in active_terms and cnt >= 1
    ]

    if not edges:
        return "graph { }"

    connected_nodes = set()
    node_strength = Counter()
    for a, b, cnt in edges:
        connected_nodes.add(a)
        connected_nodes.add(b)
        node_strength[a] += cnt
        node_strength[b] += cnt

    max_score = max(candidates[t] for t in connected_nodes) or 1.0
    max_strength = max(node_strength.values()) or 1

    selected = sorted(
        connected_nodes,
        key=lambda t: 0.5 * (candidates[t] / max_score) + 0.5 * (node_strength[t] / max_strength),
        reverse=True,
    )[:max_nodes]

    selected = _prune_subset_nodes(selected, edges)
    selected_set = set(selected)

    final_edges = sorted(
        [(a, b, cnt) for a, b, cnt in edges if a in selected_set and b in selected_set],
        key=lambda e: e[2],
        reverse=True,
    )

    if not final_edges:
        return "graph { }"

    lines = [
        "graph {",
        "  rankdir=LR;",
        '  node [shape=box, style="rounded,filled", fillcolor="lightblue", fontname="Helvetica"];',
        '  edge [color="gray50", fontname="Helvetica", fontsize=10];',
    ]

    for term in selected:
        label = _format_label(term, raw_corpus)
        lines.append(f"  {json.dumps(term)} [label={json.dumps(label)}];")

    for a, b, cnt in final_edges:
        lines.append(
            f"  {json.dumps(a)} -- {json.dumps(b)} [label={json.dumps(str(cnt))}];"
        )

    lines.append("}")
    return "\n".join(lines)
