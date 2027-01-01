import numpy as np
import pytest

from knowledge_index import build_index, load_index, split_notes


NOTES = "## mean-01\nArithmetic mean.\n\n## test-01\nCompare with a target.\n"


def test_reload_by_stable_id_and_vector(tmp_path):
    chunks = split_notes(NOTES)
    matrix = np.array([[3, 0], [0, 4]], dtype=np.float32)
    build_index(chunks, matrix, tmp_path, model_name="test")
    index = load_index(tmp_path, model_name="test")
    assert index.get("mean-01") == {"source_id": "mean-01", "text": "Arithmetic mean."}
    assert index.get("unknown") is None
    assert index.search([0, 5], k=1) == [("test-01", 1.0)]
    assert matrix.tolist() == [[3, 0], [0, 4]]


def test_reorder_and_rebuild_preserve_id_mapping(tmp_path):
    chunks = split_notes(NOTES)
    vectors = np.eye(2)
    for step in (1, -1):
        build_index(chunks[::step], vectors[::step], tmp_path, model_name="demo")
        index = load_index(tmp_path, model_name="demo")
        assert index.get("mean-01") == chunks[0]
        assert index.search([10, 0], k=10) == [("mean-01", 1.0), ("test-01", 0.0)]
    with pytest.raises(ValueError, match="model"):
        load_index(tmp_path, model_name="other")


@pytest.mark.parametrize("bad", ["", "## missing", "## id\ntext\n## id\nmore", "## bad id\ntext"])
def test_bad_notes(bad):
    with pytest.raises(ValueError):
        split_notes(bad)


@pytest.mark.parametrize("bad", [[[1, 0]], [[0, 0], [1, 0]], [[1, np.nan], [0, 1]]])
def test_bad_rebuild_keeps_last_good_snapshot(tmp_path, bad):
    chunks = split_notes(NOTES)
    build_index(chunks, np.eye(2), tmp_path)
    with pytest.raises(ValueError):
        build_index(chunks, bad, tmp_path)
    assert load_index(tmp_path).get("mean-01") == chunks[0]


def test_cosine_and_invalid_queries(tmp_path):
    index = build_index(split_notes(NOTES), [[30, 40], [1, 0]], tmp_path)
    matches = index.search([9, 0])
    assert matches[0] == ("test-01", 1.0)
    assert matches[1][1] == pytest.approx(0.6)
    for vector in ([0, 0], [np.inf, 0], [1, 2, 3]):
        with pytest.raises(ValueError):
            index.search(vector)
    with pytest.raises(ValueError):
        index.search([1, 0], k=0)


def test_no_truncation_or_blank_input():
    from unittest.mock import Mock
    from knowledge_index import embed

    model = Mock(max_seq_length=2)
    model.tokenizer.return_value = {"input_ids": [[1, 2, 3]]}
    for invalid in ([], [" "], ["too many tokens"]):
        with pytest.raises(ValueError):
            embed(model, invalid)
    model.encode.assert_not_called()
