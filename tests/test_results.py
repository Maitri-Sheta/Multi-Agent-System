"""Synthetic F10 checks using the real upstream contracts."""

import json

import pandas as pd
import pytest

from profiling import profile_dataframe
from reporting import build_statistical_report
from results import prepare_results
from statistical_agent import analyze


@pytest.fixture
def run():
    frame = pd.DataFrame({"employee_id": [1, 2, 3, 4], "years": [1, 2, 3, 4],
                          "salary": [100, 200, 300, None]})
    profile = profile_dataframe(frame)
    mean = analyze(frame, profile, lambda _: '{"column":"salary","method":"mean"}',
                   finding_id="m1", guidance={"source_id": "mean-01", "text": "Include n."})
    test = analyze(frame, profile, lambda _: '{"column":"salary","method":"ttest_1samp"}',
                   finding_id="t1", benchmark=100, benchmark_column="salary")
    results = [mean, test]
    return frame, profile, results, build_statistical_report(results, profile=profile)


def test_download_and_chart_are_run_local(run):
    choice = {"kind": "scatter", "x": "years", "y": "salary"}
    first = prepare_results(*run, [choice])
    second = prepare_results(*run, [choice])
    assert first["download"] == run[3]["markdown"].encode("utf-8")
    assert b"mean-01" in first["download"]
    assert len(first["figures"][0].axes[0].collections[0].get_offsets()) == 3
    assert first["figures"][0] is not second["figures"][0]
    run[2][0]["finding"]["source_ids"].clear()
    assert first["findings"][0]["source_ids"] == ["mean-01"]


@pytest.mark.parametrize("wrong", ["999.0", "200.01", "2e5"])
@pytest.mark.parametrize("target", ["claim", "download", "both"])
def test_injected_number(run, target, wrong):
    report = run[3]
    claim = report["claims"][0]
    if target != "download":
        claim["text"] = claim["text"].replace("200.0", wrong)
    if target != "claim":
        report["markdown"] = report["markdown"].replace("200.0", wrong)
    with pytest.raises(ValueError):
        prepare_results(*run)


@pytest.mark.parametrize("bad", ["count", "cause", "duplicate", "missing", "citation", "p", "extra"])
def test_unsupported_output(run, bad):
    report = run[3]
    claims = report["claims"]
    if bad == "duplicate":
        claims[1] = claims[0]
    elif bad == "missing":
        claims.pop()
    elif bad == "citation":
        report["markdown"] = report["markdown"].replace("mean-01", "invented")
    elif bad == "extra":
        report["markdown"] += "Salary rose by 80%."
    else:
        claim = claims[int(bad == "p")]
        old = claim["text"]
        claim["text"] = {"count": old.replace("3 observations", "4 observations"),
                         "cause": old + " Years caused higher pay.",
                         "p": old.replace(str(run[2][1]["finding"]["value"]), "0.01")}[bad]
        report["markdown"] = report["markdown"].replace(old, claim["text"])
    with pytest.raises(ValueError):
        prepare_results(*run)


@pytest.mark.parametrize("index,key", [(0, "value"), (1, "statistic"), (1, "value")])
def test_even_a_consistent_report_must_match_current_frame(run, index, key):
    frame, profile, results, _ = run
    results[index]["finding"][key] = 0.05
    with pytest.raises(ValueError):
        prepare_results(frame, profile, results, build_statistical_report(results, profile=profile))


def test_stale_profile_and_forbidden_chart(run):
    with pytest.raises(ValueError):
        prepare_results(*run, [{"kind": "histogram", "x": "employee_id"}])
    run[0].loc[3, "salary"] = 400
    with pytest.raises(ValueError):
        prepare_results(*run)


def test_accepted_plan_can_reorder_and_use_plain_style(run, monkeypatch):
    frame, profile, results, _ = run
    plan = [{"id": "F2", "style": "technical"}, {"id": "F1", "style": "plain"}]
    monkeypatch.setattr("reporting.agent.request_plan", lambda *_: json.dumps({"order": plan}))
    report = build_statistical_report(results, profile=profile, use_groq=True)
    assert report["status"] == "accepted" and "Average salary" in report["markdown"]
    assert prepare_results(frame, profile, results, report)["download"] == report["markdown"].encode()
    report["claims"][1]["text"] = report["claims"][1]["text"].replace("200.0", "999")
    report["markdown"] = report["markdown"].replace("200.0", "999")
    with pytest.raises(ValueError, match="claims"):
        prepare_results(frame, profile, results, report)


def test_same_profile_different_upload(run):
    frame, profile, results, report = run
    other = frame.assign(salary=frame["salary"] + 10)
    assert profile_dataframe(other) == profile
    with pytest.raises(ValueError, match="finding value"):
        prepare_results(other, profile, results, report)


def test_missing_guidance_and_empty_results(run):
    frame, profile, _, _ = run
    result = analyze(frame, profile, lambda _: '{"column":"salary","method":"mean"}',
                     finding_id="m2", search=lambda *args, **kwargs: [])
    for items in ([], [result]):
        report = build_statistical_report(items, profile=profile)
        output = prepare_results(frame, profile, items, report)
        assert output["figures"] == []
        message = b"No matching method guidance found." if items else b"No verified findings"
        assert message in output["download"]


@pytest.mark.parametrize("bad", [None, {}, {"status": "accepted", "claims": [None]}])
def test_malformed_report(run, bad):
    with pytest.raises(ValueError):
        prepare_results(*run[:3], bad)


def test_fallback_and_skips(run, monkeypatch):
    frame, profile, results, _ = run
    monkeypatch.setattr("reporting.agent.request_plan", lambda *_: "Years caused pay.")
    skip = {"finding": None, "skip_reason": "Insufficient observations."}
    for items in ([skip], [*results, skip]):
        report = build_statistical_report(items, profile=profile, use_groq=True)
        output = prepare_results(frame, profile, items, report)
        assert b"Insufficient observations." in output["download"]
        assert output["warnings"] == report["warnings"]
        assert len(output["findings"]) == len(items) - 1
