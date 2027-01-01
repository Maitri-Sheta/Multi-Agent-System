"""Build the F05 snapshot and illustrate a single vector lookup."""
import argparse

from . import DEFAULT_DIR, NOTES, build_index, embed, load_encoder, load_index, split_notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use the cached model only")
    parser.add_argument("--query", default="How do I average salaries when some entries are blank?")
    args = parser.parse_args()
    chunks = split_notes(NOTES.read_text(encoding="utf-8"))
    model = load_encoder(offline=args.offline)
    vectors = embed(model, [chunk["text"] for chunk in chunks])
    print("Embedding matrix:", vectors.shape)
    print("First six coordinates of the first note:", vectors[0, :6])
    build_index(chunks, vectors)
    index = load_index()
    for chunk in chunks:
        if index.get(chunk["source_id"]) != chunk:
            raise RuntimeError("Source lookup changed on reload.")
    print("Reloaded all source IDs from", DEFAULT_DIR / "notes.npz")
    query = embed(model, [args.query])[0]
    print("Question:", args.query)
    for source_id, score in index.search(query):
        print(f"{score:.4f}  {source_id}  {index.get(source_id)['text']}")


if __name__ == "__main__":
    main()
