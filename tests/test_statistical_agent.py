import json
from unittest.mock import Mock

import pandas as pd
import pytest

from profiling import profile_dataframe
from statistical_agent import analyze


@pytest.fixture
def sample():
    frame = pd.DataFrame({"employee_id": [1, 2, 3, 4], "years": [1, 2, 3, 4],
                          "salary": [100, 200, 300, None]})
    return frame, profile_dataframe(frame)


def model(method="mean", column="salary"):
    return Mock(return_value=json.dumps({"method": method, "column": column}))


def test_offline_profile_with_custom_identifier(sample, monkeypatch):
    from profiling.agent import run_profiling_agent

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    frame, _ = sample
    review = run_profiling_agent(frame, id_columns=["years"])
    assert review["status"] == "offline"
    ask = model()
    result = analyze(frame, review["profile"], ask, finding_id="m1")
    assert result["finding"]["value"] == 200
    assert "years" not in ask.call_args.args[0]


@pytest.mark.parametrize("change", [{"identifiers": [], "numeric": ["employee_id"]},
                                    {"rows": 3}, {"missing": {}}, {"numeric": ["unknown"]}])
def test_inconsistent_profile_skips_before_model(sample, change):
    frame, profile = sample
    ask = model(column="employee_id")
    result = analyze(frame, {**profile, **change}, ask, finding_id="m1")
    assert result["finding"] is None and result["skip_reason"]
    ask.assert_not_called()


def test_restricted_measurements(sample):
    frame, profile = sample
    ask = model()
    result = analyze(frame, {**profile, "numeric": ["salary"]}, ask, finding_id="m1")
    assert result["finding"]["n"] == 3
    assert "years" not in ask.call_args.args[0]


def test_mean_contract(sample):
    ask = model()
    note = {"source_id": "mean-01", "text": "Report the number of non-missing values."}
    result = analyze(*sample, ask, finding_id="m1", guidance=note)
    assert result["finding"] == {"id": "m1", "column": "salary", "metric": "mean",
                                 "value": 200, "n": 3, "source_ids": ["mean-01"]}
    prompt = ask.call_args.args[0]
    assert note["text"] in prompt
    assert "employee_id" not in prompt and "300" not in prompt


def test_comparison(sample):
    result = analyze(*sample, model("ttest_1samp"), finding_id="t1", benchmark=100, benchmark_column="salary")
    finding = result["finding"]
    assert finding["metric"] == "two_sided_p_value"
    assert finding["value"] == pytest.approx(0.2254033308)
    assert finding["n"] == 3 and finding["source_ids"] == []
    assert result["benchmark"] == 100 and result["guidance_reason"]


@pytest.mark.parametrize("values", [[1, None, None, None], [2]*4, [None]*4,
                                    ["bad"]*4, [1, 2, float("inf"), None]])
def test_invalid_comparison(sample, values):
    frame = sample[0].assign(salary=values)
    result = analyze(frame, profile_dataframe(frame), model("ttest_1samp"),
                     finding_id="t1", benchmark=100, benchmark_column="salary")
    assert result["finding"] is None and result["skip_reason"]


@pytest.mark.parametrize("ask", [model(column="employee_id"), model(column="unknown"),
                                 model("exec"), model("ttest_1samp"), Mock(return_value="bad"),
                                 Mock(return_value="[]"), Mock(side_effect=TimeoutError())])
def test_bad_recommendation(sample, ask):
    result = analyze(*sample, ask, finding_id="m1")
    assert result["finding"] is None and result["skip_reason"]


def test_wrong_benchmark_column(sample):
    result = analyze(*sample, model("ttest_1samp", "years"), finding_id="t2",
                     benchmark=100, benchmark_column="salary")
    assert result["finding"] is None and result["skip_reason"]


@pytest.mark.parametrize("benchmark", [None, True, float("nan"), "100"])
def test_invalid_benchmark(sample, benchmark):
    ask = model("ttest_1samp")
    result = analyze(*sample, ask, finding_id="t3", benchmark=benchmark, benchmark_column="salary")
    assert result["finding"] is None and result["skip_reason"]
    ask.assert_not_called()


def test_mean_cannot_replace_comparison(sample):
    result = analyze(*sample, model(), finding_id="t4", benchmark=100, benchmark_column="salary")
    assert result["finding"] is None and result["skip_reason"]
