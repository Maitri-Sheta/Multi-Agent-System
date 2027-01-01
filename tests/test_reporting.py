import json
from unittest.mock import Mock

import pandas as pd
import pytest

from profiling import profile_dataframe
from reporting import build_report


SAMPLE = {"id": "m1", "column": "salary", "metric": "mean", "value": 200,
          "n": 3, "source_ids": ["mean-01"]}
PROFILE = profile_dataframe(pd.DataFrame({"employee_id": [1, 2, 3, 4],
                                          "salary": [100, 200, 300, None]}))


def test_report_contract():
    report = build_report([SAMPLE], profile=PROFILE)
    assert report["claims"] == [
        {"finding_id": "m1", "text": "Mean salary was 200 across 3 observations."}
    ]
    assert "mean-01" in report["markdown"]
    assert "m1" in report["markdown"]
    assert "Excluded 1 missing value" in report["markdown"]


def test_agent_reorders_without_changing_evidence(monkeypatch):
    monkeypatch.setenv("CREWAI_DISABLE_VERSION_CHECK", "true")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "false")
    monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", "true")
    from crewai import BaseLLM

    class Editor(BaseLLM):
        def call(self, messages, **kwargs):
            self.seen = str(messages)
            return ('Final Answer: {"order":[{"id":"F2","style":"plain"},'
                    '{"id":"F1","style":"technical"}]}')

    model = Editor(model="offline-test")
    largest = dict(SAMPLE, id="max1", metric="max", value=300, source_ids=[])
    report = build_report([largest, SAMPLE], profile=PROFILE, llm=model)
    assert report["status"] == "accepted"
    assert [c["finding_id"] for c in report["claims"]] == ["m1", "max1"]
    assert report["claims"][0]["text"] == "Average salary was 200 across 3 observations."
    assert "salary" not in model.seen and "mean-01" not in model.seen
    assert "No method reference supplied" in report["markdown"]


@pytest.mark.parametrize("change", [
    {"n": 4}, {"n": 0}, {"n": True}, {"column": "employee_id"}, {"column": "unknown"},
    {"value": float("inf")}, {"value": float("nan")}, {"metric": "unknown"},
    {"source_ids": ["untrusted\n# heading"]},
])
def test_invalid_evidence_is_blocked_before_inference(change):
    with pytest.raises(ValueError):
        build_report([dict(SAMPLE, **change)], profile=PROFILE)


@pytest.mark.parametrize("draft,warning", [
    ('{"order":[{"id":"F1","style":"plain","value":250}]}', "invalid_plan"),
    ('{"order":[{"id":"F3","style":"plain"}]}', "unverified_finding_ids"),
    ('{"order":[]}', "unverified_finding_ids"),
    ("Experience caused salary growth.", "unsupported_causality"),
    ("not JSON", "invalid_plan"),
])
def test_untrusted_model_output_never_reaches_markdown(monkeypatch, draft, warning):
    monkeypatch.setattr("reporting.agent.request_plan", Mock(return_value=draft))
    report = build_report([SAMPLE], use_groq=True)
    assert report["status"] == "fallback"
    assert report["warnings"] == [warning]
    assert report["claims"] == build_report([SAMPLE])["claims"]
    assert "250" not in report["markdown"] and "Experience" not in report["markdown"]


def test_timeout_and_empty_input(monkeypatch):
    ask = Mock(side_effect=TimeoutError("private"))
    monkeypatch.setattr("reporting.agent.request_plan", ask)
    assert not build_report([], use_groq=True)["claims"]
    ask.assert_not_called()
    report = build_report([SAMPLE], use_groq=True)
    assert "private" not in json.dumps(report)
    assert report["warnings"] == ["agent_unavailable"]


def test_duplicate_ids_and_markdown_escaping():
    with pytest.raises(ValueError):
        build_report([SAMPLE, SAMPLE])
    report = build_report([dict(SAMPLE, column="<script>[x](url)")])
    assert "<script>" not in report["markdown"]
    assert "[x](url)" not in report["markdown"]
