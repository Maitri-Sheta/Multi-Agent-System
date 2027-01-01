import json
from unittest.mock import Mock

import pandas as pd
import pytest

from profiling import profile_dataframe
from reporting import build_statistical_report
from retrieval import METHOD_SOURCES, QUESTIONS, search_index
from statistical_agent import analyze


FRAME = pd.DataFrame({"employee_id": [1, 2, 3, 4], "salary": [100, 200, 300, None]})
PROFILE = profile_dataframe(FRAME)
NOTE = {"source_id": "mean-01", "text": "Report the number of non-missing values."}


def recommend(method="mean"):
    return Mock(return_value=json.dumps({"method": method, "column": "salary"}))


def prompt_guidance(ask):
    prompt = ask.call_args.args[0]
    return json.loads(prompt[prompt.index("{"):])["guidance"]


def run(search, ask, **options):
    return analyze(FRAME, PROFILE, ask, finding_id="m1", search=search, **options)


def test_ranked_guidance_reaches_prompt_without_upload_data():
    search = Mock(return_value=iter([{"method": "ttest_1samp", **NOTE, "text": "Wrong method"},
                                     {**NOTE, "private": "never include"}, {"source_id": "other", "text": "Lower rank"}]))
    ask = recommend()
    result = run(search, ask)
    query, = search.call_args.args
    assert "mean" in query and "salary" not in query and "300" not in query
    prompt = ask.call_args.args[0]
    assert prompt_guidance(ask) == NOTE["text"]
    assert all(s not in prompt for s in ("Wrong method", "never include", "Lower rank", "employee_id", "300"))
    assert result["finding"]["source_ids"] == ["mean-01"]
    assert result["finding"]["value"] == 200 and result["guidance_reason"] is None


def test_comparison_uses_a_method_question_without_the_benchmark():
    note = {"source_id": "test-01", "text": "Check independence before a one-sample t-test."}
    search = Mock(return_value=[note])
    ask = recommend("ttest_1samp")
    result = run(search, ask, benchmark=123, benchmark_column="salary")
    query, = search.call_args.args
    assert "one-sample t-test" in query and "123" not in query
    assert prompt_guidance(ask) == note["text"]
    assert result["finding"]["source_ids"] == ["test-01"]


@pytest.mark.parametrize("hits", [[], None, [None], [{"text": "no id"}],
                                  [{**NOTE, "source_id": "bad id"}], [{**NOTE, "text": " "}],
                                  [{**NOTE, "method": "median"}]])
def test_no_usable_match_has_no_citation(hits):
    ask = recommend()
    result = run(Mock(return_value=hits), ask)
    assert result["guidance_reason"] and result["finding"]["source_ids"] == []
    assert prompt_guidance(ask) is None


def test_error_after_success_never_reuses_context_or_exposes_exception():
    search = Mock(side_effect=[[NOTE], TimeoutError("private")])
    assert run(search, recommend())["finding"]["source_ids"] == ["mean-01"]
    ask = recommend()
    result = run(search, ask)
    assert result["finding"]["source_ids"] == [] and result["guidance_reason"]
    assert "private" not in str(result) and prompt_guidance(ask) is None


def test_invalid_request_does_not_search():
    search, ask = Mock(), recommend()
    assert run(search, ask, benchmark=100)["skip_reason"]
    search.assert_not_called()
    ask.assert_not_called()


def test_model_cannot_add_a_citation():
    ask = Mock(return_value='{"method":"mean","column":"salary","source_ids":["fake"]}')
    assert run(Mock(return_value=[]), ask)["finding"] is None


def test_explicit_guidance_cannot_mask_a_search_miss():
    search, ask = Mock(), recommend()
    assert run(search, ask, guidance=NOTE)["skip_reason"]
    search.assert_not_called()
    ask.assert_not_called()


def test_oversized_hit_is_skipped_and_search_stops_at_first_valid_note():
    def hits(query):
        yield {**NOTE, "text": "x" * 2001}
        yield NOTE
        pytest.fail("Consumed results beyond the chosen note")

    assert run(hits, recommend())["finding"]["source_ids"] == ["mean-01"]


def test_index_search_filters_by_method_score_and_resolved_id():
    index = Mock()
    index.search.return_value = [("scatter-01", 0.95), ("mean-01", 0.8)]
    index.get.return_value = NOTE
    embed = Mock(return_value=[[1, 0]])
    def search(query):
        return search_index(index, embed, query)

    result = run(search, recommend())
    embed.assert_called_once_with([QUESTIONS["mean"]])
    index.search.assert_called_once_with([1, 0], k=5)
    index.get.assert_called_once_with("mean-01")
    assert result["guidance"] == NOTE
    assert result["finding"]["source_ids"] == ["mean-01"]

    index.get.return_value = {**NOTE, "source_id": "wrong"}
    assert run(search, recommend())["finding"]["source_ids"] == []
    index.get.return_value = NOTE
    for score in (0.01, float("nan")):
        index.search.return_value = [("mean-01", score)]
        assert run(search, recommend())["finding"]["source_ids"] == []


def test_f05_handoff_after_reload(tmp_path):
    import knowledge_index as knowledge
    comparison = {"source_id": "comparison-01", "text": "Compare to a fixed target."}
    knowledge.build_index([NOTE, comparison], [[1, 0], [0, 1]], tmp_path, model_name="synthetic")
    index = knowledge.load_index(tmp_path, model_name="synthetic")

    def search(query):
        return search_index(index, lambda texts: [[0, 1]], query)

    assert run(search, recommend())["finding"]["source_ids"] == []
    ask = recommend("ttest_1samp")
    result = run(search, ask, benchmark=100, benchmark_column="salary")
    assert prompt_guidance(ask) == comparison["text"]
    assert result["finding"]["source_ids"] == ["comparison-01"]
    assert result["guidance"] == comparison


def test_real_index_guides_both_methods(tmp_path):
    """Optional offline check after the MiniLM model has been cached."""
    import os
    if os.environ.get("RUN_MINILM_TESTS") != "1":
        pytest.skip("Set RUN_MINILM_TESTS=1 after running python -m knowledge_index")

    from knowledge_index import NOTES, build_index, embed, load_encoder, load_index, split_notes

    encoder = load_encoder(offline=True)
    chunks = split_notes(NOTES.read_text(encoding="utf-8"))
    build_index(chunks, embed(encoder, [note["text"] for note in chunks]), tmp_path)
    index = load_index(tmp_path)

    def search(query):
        return search_index(index, lambda texts: embed(encoder, texts), query)

    for method, options in [
        ("mean", {}),
        ("ttest_1samp", {"benchmark": 100, "benchmark_column": "salary"}),
    ]:
        ask = recommend(method)
        result = run(search, ask, **options)
        note = result["guidance"]
        assert note["source_id"] in METHOD_SOURCES[QUESTIONS[method]]
        assert prompt_guidance(ask) == note["text"]
        assert result["finding"]["source_ids"] == [note["source_id"]]
        assert result["finding"]["n"] == 3
        value = 200 if method == "mean" else 0.2254033308
        assert result["finding"]["value"] == pytest.approx(value)
        report = build_statistical_report([result], profile=PROFILE)
        assert f"Method guidance from {note['source_id']}" in report["markdown"]
