import json
from unittest.mock import Mock

import pandas as pd
import pytest

from profiling import profile_dataframe
import reporting
import statistical_agent as stats


FRAME = pd.DataFrame({"base salary": [100, 200, 300, None], "fixed": [1] * 4})
PROFILE = profile_dataframe(FRAME)


def result(column="base salary", benchmark=None):
    method = "mean" if benchmark is None else "ttest_1samp"
    ask = Mock(return_value=json.dumps({"column": column, "method": method}))
    return stats.analyze(FRAME, PROFILE, ask, finding_id="m1" if benchmark is None else "t1",
                         benchmark=benchmark, benchmark_column=column if benchmark is not None else None)


def test_comparison_report():
    finding = result(benchmark=100)["finding"]
    report = reporting.build_report([finding], profile=PROFILE)
    assert finding["value"] == pytest.approx(0.2254033308)
    claim = report["claims"][0]
    assert claim["finding_id"] == "t1"
    for part in ("two-sided", "100.0", str(finding["statistic"]), str(finding["value"]), "3 observations"):
        assert part in claim["text"]
    assert "Excluded 1 missing value" in report["markdown"]
    assert claim["text"] in report["markdown"]


def test_mixed_results_and_skips(monkeypatch):
    plan = Mock(return_value='{"order":[{"id":"F2","style":"plain"},{"id":"F1","style":"technical"}]}')
    monkeypatch.setattr("reporting.agent.request_plan", plan)
    skipped = result("fixed", 100)
    report = reporting.build_statistical_report(
        [result(), result(benchmark=100), skipped], profile=PROFILE, use_groq=True)
    assert report["status"] == "accepted"
    assert [c["finding_id"] for c in report["claims"]] == ["t1", "m1"]
    assert skipped["skip_reason"] in report["markdown"]
    assert "base salary" not in str(plan.call_args)
    assert skipped["skip_reason"] not in str(plan.call_args)
    empty = reporting.build_statistical_report([skipped], profile=PROFILE, use_groq=True)
    assert not empty["claims"] and skipped["skip_reason"] in empty["markdown"]
    plan.assert_called_once()


@pytest.mark.parametrize("change", [{"value": -0.1}, {"value": 1.1}, {"n": 1},
                                    {"benchmark": None}, {"statistic": float("inf")}])
def test_invalid_comparison_rejected(change):
    with pytest.raises(ValueError):
        reporting.build_report([{**result(benchmark=100)["finding"], **change}])


def test_id_is_stable_and_distinguishes_benchmarks():
    def make(value):
        return stats.make_finding_id("sample run", "base salary", value)

    assert make(100) == make(100.0)
    assert len({make(None), make(100), make(200)}) == 3
    finding = result(benchmark=100)["finding"]
    reporting.build_report([{**finding, "id": make(100)}], profile=PROFILE)


def test_unsafe_ids_skip_before_model():
    ask = Mock()
    for finding_id, guidance in [("bad id", None), ("ok", {"source_id": "bad id", "text": "note"})]:
        output = stats.analyze(FRAME, PROFILE, ask, finding_id=finding_id, guidance=guidance)
        assert output["finding"] is None and output["skip_reason"]
    ask.assert_not_called()
