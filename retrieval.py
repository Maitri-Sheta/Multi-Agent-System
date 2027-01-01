"""F06: select one curated method note for the current statistical request."""

import math
import re
from collections.abc import Callable, Iterable, Mapping
from itertools import islice


Search = Callable[[str], Iterable[Mapping] | None]

QUESTIONS = {
    "mean": "How should I calculate the arithmetic mean and report the non-missing sample size?",
    "ttest_1samp": "What assumptions and interpretation apply to a two-sided one-sample t-test against a benchmark?",
}

# F05 also indexes chart and data-quality notes. A nearest neighbor alone
# does not establish that the note is applicable to this calculation.
METHOD_SOURCES = {
    QUESTIONS["mean"]: {"mean-01"},
    QUESTIONS["ttest_1samp"]: {"comparison-01", "interpretation-01", "interpretation-02"},
}


def search_index(index, embed, query: str):
    """Resolve ranked F05 cosine matches, using the same encoder as the index."""
    allowed = METHOD_SOURCES[query]
    vector = embed([query])[0]
    for source_id, score in index.search(vector, k=5):
        if source_id not in allowed or not math.isfinite(score) or score < 0.35:
            continue
        note = index.get(source_id)
        if note and note.get("source_id") == source_id:
            yield note


def retrieve_guidance(method: str, search: Search) -> tuple[dict[str, str] | None, str | None]:
    """Search only general method questions, never a frame or a user-provided label.

    The index supplies relevant hits in rank order, filtering by its own score
    convention. Each hit needs source_id and text, with an optional method tag.
    """
    query = QUESTIONS[method]
    try:
        hits = search(query)
        if hits is not None:
            for hit in islice(hits, 5):
                if not isinstance(hit, Mapping) or hit.get("method", method) != method:
                    continue
                source, text = hit.get("source_id"), hit.get("text")
                if not isinstance(source, str) or not re.fullmatch(r"[\w.-]+", source):
                    continue
                if isinstance(text, str) and text.strip() and len(text) <= 2000:
                    return {"source_id": source, "text": text.strip()}, None
    except Exception:
        return None, "Method guidance search unavailable."
    return None, "No matching method guidance found."
