"""F05: index trusted, curated statistical notes on the local CPU."""

from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import faiss
import numpy as np


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
NOTES = Path(__file__).with_name("methods.md")
DEFAULT_DIR = NOTES.parent.parent / "outputs" / "knowledge"


def split_notes(markdown):
    """One short section per method rule. IDs come from headings, never row numbers."""
    chunks = {}
    for section in re.split(r"^## ", markdown, flags=re.MULTILINE):
        if not section.strip():
            continue
        key, _, body = section.partition("\n")
        key, body = key.strip(), body.strip()
        if not re.fullmatch(r"[a-z][a-z0-9-]*", key) or not body or key in chunks:
            raise ValueError("Each note needs a unique source ID and nonempty text.")
        chunks[key] = body
    if not chunks:
        raise ValueError("No guidance to index.")
    return [{"source_id": key, "text": body} for key, body in chunks.items()]


def load_encoder(*, offline=False):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        MODEL_NAME, device="cpu", local_files_only=offline,
        model_kwargs={"use_safetensors": True},
    )


def embed(encoder, texts):
    """Use the same encoder for notes and queries. Reject silent truncation."""
    if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Expected nonempty text.")
    tokens = encoder.tokenizer(texts, truncation=False, padding=False)["input_ids"]
    if any(len(row) > encoder.max_seq_length for row in tokens):
        raise ValueError("Text exceeds the model token limit. Split it first.")
    return encoder.encode(texts, convert_to_numpy=True, show_progress_bar=False)


def _normalized(vectors):
    matrix = np.array(vectors, dtype=np.float32, order="C", copy=True)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite, nonempty matrix.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Each vector needs a nonzero finite length.")
    return matrix / norms


class KnowledgeIndex:
    def __init__(self, chunks, vectors):
        self._notes = {}
        for chunk in chunks:
            key, text = chunk["source_id"], chunk["text"]
            if not re.fullmatch(r"[a-z][a-z0-9-]*", key) or key in self._notes or not text.strip():
                raise ValueError("Invalid or duplicate note.")
            self._notes[key] = text
        self._ids = list(self._notes)
        matrix = _normalized(vectors)
        if len(matrix) != len(self._ids):
            raise ValueError("Expected one vector per note.")
        self._index = faiss.IndexFlatIP(matrix.shape[1])
        self._index.add(matrix)

    def get(self, source_id):
        """Resolve an ID into the F04 guidance contract."""
        if source_id not in self._notes:
            return None
        return {"source_id": source_id, "text": self._notes[source_id]}

    def search(self, query_vector, k=3):
        """Return (source_id, cosine similarity) pairs. F06 decides relevance."""
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer.")
        query = _normalized([query_vector])
        if query.shape[1] != self._index.d:
            raise ValueError("Query and index dimensions differ.")
        scores, rows = self._index.search(query, min(k, len(self._ids)))
        return [(self._ids[i], float(score)) for i, score in zip(rows[0], scores[0])]


def build_index(chunks, vectors, directory=DEFAULT_DIR, *, model_name=MODEL_NAME):
    """Persist the flat index's vectors and IDs together in one atomic snapshot."""
    chunks = list(chunks)
    index = KnowledgeIndex(chunks, vectors)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with path.open("wb") as handle:
            np.savez(handle, model=model_name, ids=[c["source_id"] for c in chunks],
                     texts=[c["text"] for c in chunks], vectors=np.asarray(vectors, dtype="float32"))
        path.replace(directory / "notes.npz")
    finally:
        path.unlink(missing_ok=True)
    return index


def load_index(directory=DEFAULT_DIR, *, model_name=MODEL_NAME):
    """Recreate the exact-search FAISS index without embedding notes again."""
    with np.load(Path(directory) / "notes.npz", allow_pickle=False) as saved:
        if saved["model"].item() != model_name:
            raise ValueError("Embedding model changed. Rebuild the index.")
        chunks = [{"source_id": key, "text": text} for key, text in
                  zip(saved["ids"].tolist(), saved["texts"].tolist(), strict=True)]
        return KnowledgeIndex(chunks, saved["vectors"])
