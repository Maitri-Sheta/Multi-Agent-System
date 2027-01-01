"""F07 contract: keep retrieval evidence attached to its verified finding."""

from unittest.mock import Mock

import pandas as pd
import pytest

from profiling import profile_dataframe
from reporting import build_statistical_report
from statistical_agent import analyze


FRAME = pd.DataFrame({"salary": [100, 200, 300, None]})
PROFILE = profile_dataframe(FRAME)
NOTE = {"source_id": "mean-01", "text": "Count non-missing values."}


def mean(search):
    return analyze(FRAME, PROFILE, Mock(return_value='{"method":"mean","column":"salary"}'),
                   finding_id="m1", search=search)


@pytest.mark.parametrize("search,reason", [
    (lambda query: [], "No matching method guidance found."),
    (Mock(side_effect=RuntimeError("private")), "Method guidance search unavailable."),
])
def test_missing_guidance_preserves_calculation(search, reason):
    report = build_statistical_report([mean(search)], profile=PROFILE)
    text = report["markdown"]
    assert reason in text
    assert "200" in text and "3 observations" in text
    assert "Method guidance from" not in text and "private" not in text


def test_citation_must_match_retrieved_note():
    result = mean(lambda query: [NOTE])
    result["finding"]["source_ids"] = ["invented"]
    with pytest.raises(ValueError, match="guidance"):
        build_statistical_report([result], profile=PROFILE)


def test_reordered_claims_keep_their_own_evidence(monkeypatch):
    plan = Mock(return_value='{"order":[{"id":"F2","style":"plain"},{"id":"F1","style":"technical"}]}')
    monkeypatch.setattr("reporting.agent.request_plan", plan)
    comparison = analyze(
        FRAME, PROFILE, Mock(return_value='{"method":"ttest_1samp","column":"salary"}'),
        finding_id="t1", benchmark=100, benchmark_column="salary", search=lambda query: [],
    )
    report = build_statistical_report([mean(lambda query: [NOTE]), comparison],
                                      profile=PROFILE, use_groq=True)
    text = report["markdown"]
    assert text.index("(finding t1)") < text.index("No matching method guidance found.") < text.index("(finding m1)")
    assert text.index("(finding m1)") < text.index("Method guidance from mean-01")
    assert NOTE["text"] not in str(plan.call_args)


def test_search_miss_cannot_carry_a_stale_citation():
    result = mean(lambda query: [])
    result["finding"]["source_ids"] = ["mean-01"]
    with pytest.raises(ValueError, match="guidance"):
        build_statistical_report([result], profile=PROFILE)
