from unittest.mock import Mock

import numpy as np
import pytest

from retrieval import QUESTIONS, retrieve_guidance, search_index


@pytest.fixture
def knowledge(monkeypatch):
    ki = pytest.importorskip("knowledge_index", exc_type=ModuleNotFoundError)
    encoder = Mock(max_seq_length=256)
    encoder.tokenizer.side_effect = lambda texts, **kw: {"input_ids": [t.split() for t in texts]}
    encoder.encode.side_effect = lambda texts, **kw: np.array([
        [1, 0] if "practical" in text or "in practice" in text else [0, 1] for text in texts
    ])
    monkeypatch.setattr(ki, "load_encoder", Mock(return_value=encoder))
    return ki


def test_rebuild_keeps_originals_and_moves_rule_without_changing_id(knowledge, tmp_path, monkeypatch):
    from knowledge_extension import rebuild

    original = knowledge.NOTES.read_text(encoding="utf-8")
    notes = tmp_path / "methods.md"
    monkeypatch.setattr(knowledge, "NOTES", notes)
    previous = None
    for markdown in (original, "## extra-01\nExtra curated note.\n\n" + original):
        notes.write_text(markdown, encoding="utf-8")
        rebuild(tmp_path)
        index = knowledge.load_index(tmp_path)
        for note in knowledge.split_notes(markdown):
            assert index.get(note["source_id"]) == note
        rule = index.get("interpretation-02")
        assert "practical" in rule["text"] and "p-value" in rule["text"]
        assert index.search([1, 0], k=1)[0][0] == rule["source_id"]
        if previous:
            assert rule == previous
        previous = rule

    def search(query):
        return search_index(index, lambda texts: [[1, 0]], query)

    assert retrieve_guidance("ttest_1samp", search) == (rule, None)
    assert not list(search(QUESTIONS["mean"]))


def test_duplicate_id_does_not_replace_snapshot(knowledge, tmp_path, monkeypatch):
    from knowledge_extension import rebuild

    rebuild(tmp_path)
    snapshot = tmp_path / "notes.npz"
    before = snapshot.read_bytes()
    conflict = tmp_path / "methods.md"
    conflict.write_text("## interpretation-02\nConflicting rule.", encoding="utf-8")
    monkeypatch.setattr(knowledge, "NOTES", conflict)
    with pytest.raises(ValueError, match="unique"):
        rebuild(tmp_path)
    assert snapshot.read_bytes() == before


def test_preview_uses_reloaded_matches_and_keeps_default_snapshot(knowledge, tmp_path, monkeypatch):
    from knowledge_extension import evaluate_rebuild

    monkeypatch.setattr(knowledge, "DEFAULT_DIR", tmp_path)
    snapshot = tmp_path / "notes.npz"
    snapshot.write_bytes(b"existing snapshot")
    matches = evaluate_rebuild()
    assert matches["interpretation-02"]["source_id"] == "interpretation-02"
    assert matches["interpretation-02"]["score"] == pytest.approx(1)
    assert "practical" in matches["interpretation-02"]["text"]
    assert set(matches) == {"interpretation-02", "mean-01", "comparison-01"}
    assert snapshot.read_bytes() == b"existing snapshot"


def test_extended_note_reaches_prompt_and_verified_report(knowledge, tmp_path):
    import json

    import pandas as pd

    from knowledge_extension import INTERPRETATION, rebuild
    from profiling import profile_dataframe
    from reporting import build_statistical_report
    from statistical_agent import analyze

    index = rebuild(tmp_path)
    frame = pd.DataFrame({"salary": [100, 200, 300, None]})
    profile = profile_dataframe(frame)
    ask = Mock(return_value='{"method":"ttest_1samp","column":"salary"}')

    def search(query):
        # The fixture places the extended rule at [1, 0] regardless of its row ID.
        return search_index(index, lambda texts: [[1, 0]], query)

    result = analyze(frame, profile, ask, finding_id="t1", benchmark=100,
                     benchmark_column="salary", search=search)
    prompt = ask.call_args.args[0]
    guidance = json.loads(prompt[prompt.index("{"):])["guidance"]
    assert guidance == INTERPRETATION.split("\n", 1)[1]
    assert result["guidance"] == {"source_id": "interpretation-02", "text": guidance}
    assert result["finding"]["source_ids"] == ["interpretation-02"]
    report = build_statistical_report([result], profile=profile)
    assert "Method guidance from interpretation-02" in report["markdown"]

    result["finding"]["source_ids"] = ["comparison-01"]
    with pytest.raises(ValueError, match="guidance"):
        build_statistical_report([result], profile=profile)
