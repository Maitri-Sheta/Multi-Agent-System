"""F08. Run python -m knowledge_extension to rebuild F05 with the extra rule."""

from tempfile import TemporaryDirectory

import knowledge_index as knowledge

from retrieval import QUESTIONS


INTERPRETATION = """## interpretation-02
A small p-value does not tell you the size or practical importance of an effect.
For a one-sample t-test, report the difference between the sample mean and the
benchmark in the original units. Consider the uncertainty in that estimate and
whether the difference matters in context."""

CHECKS = {
    "interpretation-02": "Does a very small p-value mean the effect is large or important in practice?",
    "mean-01": QUESTIONS["mean"],
    "comparison-01": QUESTIONS["ttest_1samp"],
}


def rebuild(directory=knowledge.DEFAULT_DIR):
    """Rebuild from curated sources using the cached F05 encoder and reload by ID."""
    return _rebuild(directory, knowledge.load_encoder(offline=True))


def _rebuild(directory, encoder):
    original = knowledge.NOTES.read_text(encoding="utf-8")
    chunks = knowledge.split_notes(original + "\n\n" + INTERPRETATION)
    vectors = knowledge.embed(encoder, [note["text"] for note in chunks])
    knowledge.build_index(chunks, vectors, directory)
    index = knowledge.load_index(directory)
    for note in chunks:
        if index.get(note["source_id"]) != note:
            raise RuntimeError(f"Source changed after reload: {note['source_id']}")
    return index


def evaluate_rebuild():
    """Check the actual first match for each fixed question on a disposable snapshot."""
    encoder = knowledge.load_encoder(offline=True)
    with TemporaryDirectory() as directory:
        index = _rebuild(directory, encoder)
        vectors = knowledge.embed(encoder, list(CHECKS.values()))
        matches = {}
        for expected, vector in zip(CHECKS, vectors, strict=True):
            source, score = index.search(vector, k=1)[0]
            note = index.get(source)
            if not note or note["source_id"] != source:
                raise ValueError("Unresolved index result.")
            matches[expected] = {**note, "score": score}
        return matches


if __name__ == "__main__":
    rebuild()
    print("Verified the extended index at", knowledge.DEFAULT_DIR / "notes.npz")
