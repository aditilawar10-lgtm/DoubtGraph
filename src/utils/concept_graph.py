import json
import re
from itertools import combinations
from collections import Counter


def build_concept_graph(keywords, retrieved_chunks):
    """
    Build a domain-independent concept association graph
    using keyword frequency and sentence co-occurrence.
    """

    if not keywords or not retrieved_chunks:
        return "graph { }"

    # Prepare keyword candidates
    candidates = {}

    for keyword, score in keywords:

        keyword = keyword.lower().strip()

        if len(keyword) < 3:
            continue

        candidates[keyword] = float(score)

    if not candidates:
        return "graph { }"

    # Extract sentences from retrieved chunks
    sentences = []

    for chunk in retrieved_chunks:

        text = chunk.get("text", "")

        parts = re.split(r"(?<=[.!?])\s+", text)

        for sentence in parts:

            sentence = " ".join(sentence.lower().split())

            if sentence:
                sentences.append(sentence)

    # Count keyword occurrences
    frequency = Counter()
    sentence_connections = Counter()

    for sentence in sentences:

        found = []

        for keyword in candidates:

            pattern = (
                r"(?<!\w)"
                + re.escape(keyword)
                + r"(?!\w)"
            )

            if re.search(pattern, sentence):
                frequency[keyword] += 1
                found.append(keyword)

        # Record concepts appearing together
        for pair in combinations(sorted(set(found)), 2):
            sentence_connections[pair] += 1

    # Keep the most frequently occurring concepts
    selected = [
        word
        for word, count in frequency.most_common(12)
        if count >= 1
    ]

    selected_set = set(selected)

    # Keep only connections between selected concepts
    edges = []

    for (first, second), weight in sentence_connections.items():

        if first in selected_set and second in selected_set:

            if weight >= 1:
                edges.append((first, second, weight))

    # Generate Graphviz graph
    lines = [
        "graph {",
        "rankdir=LR",
        'node [shape=box, style="rounded,filled", fillcolor="lightblue"]',
        'edge [color="gray"]'
    ]

    # Add nodes
    for word in selected:

        lines.append(
            f"{json.dumps(word)}"
        )

    # Add weighted connections
    for first, second, weight in edges:

        lines.append(
            f"{json.dumps(first)} -- {json.dumps(second)} "
            f'[label="{weight}"]'
        )

    lines.append("}")

    return "\n".join(lines)