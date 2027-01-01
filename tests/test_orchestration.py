"""F09 contract: one CSV in, isolated verified report and figure out."""

import os

import pytest

for key, value in {
    "CREWAI_TRACING_ENABLED": "false", "CREWAI_DISABLE_TELEMETRY": "true",
    "CREWAI_DISABLE_VERSION_CHECK": "true", "OTEL_SDK_DISABLED": "true",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
}.items():
    os.environ[key] = value

from orchestration import parse_csv, run_csv

SAMPLE = b"employee_id,years,salary,private\n1,1,100,secret\n2,2,200,a\n3,3,300,b\n4,4,,c\n"


@pytest.mark.parametrize("data", [
    b"", b"x\n", b"x,x\n1,2", b"x, \n1,2", b"x,y\n1", b"x\n1,2",
    b'x\n"unclosed', b"x\n\xff", b"x\n1\x00", b"x\n" + b"a" * 5_000_001,
])
def test_invalid_upload(data):
    with pytest.raises(ValueError):
        parse_csv(data)


from crewai import BaseLLM


class Replay(BaseLLM):
    def __init__(self, chart='{"kind":"scatter","x":"C1","y":"C2"}', method="mean"):
        super().__init__(model="offline-test")
        self.requests = []
        self.answers = iter([
            "Thought: Read the profile.\nAction: profile_evidence\nAction Input: {}",
            'Final Answer: {"choice":"M3"}',
            "Final Answer: " + chart,
            'Final Answer: {"method":"' + method + '","column":"C2"}',
            'Final Answer: {"order":[{"id":"F1","style":"plain"}]}',
        ])

    def supports_function_calling(self):
        return False

    def call(self, messages, **kwargs):
        self.requests.append(str(messages))
        return next(self.answers)


def test_real_flow_with_scripted_model():
    model = Replay()
    def search(query):
        return [{"source_id": "mean-01", "text": "Count recorded measurements."}]

    run = run_csv(SAMPLE, llm=model, measurement="salary", search=search)
    assert run["quality"]["status"] == "accepted"
    assert run["chart"] == {"kind": "scatter", "x": "years", "y": "salary"}
    assert len(run["figure"].axes[0].collections[0].get_offsets()) == 3
    assert run["results"][0]["finding"]["value"] == 200
    assert run["report"]["status"] == "accepted"
    assert "mean-01" in run["report"]["markdown"]
    assert len(model.requests) == 5
    assert "Count recorded measurements" in model.requests[3]
    for label in ("employee_id", "salary", "secret", "years"):
        assert all(label not in req for req in model.requests)


def test_isolation_and_benchmark():
    first = run_csv(SAMPLE, llm=Replay(), measurement="salary", search=lambda q: [])
    second = run_csv(SAMPLE.replace(b"salary", b"income").replace(b"300", b"900"),
                     llm=Replay(method="ttest_1samp"), measurement="income",
                     benchmark=100, search=lambda q: [])
    assert first["run_id"] != second["run_id"]
    assert first["figure"] is not second["figure"]
    assert "salary" not in second["report"]["markdown"]
    assert "income" not in first["report"]["markdown"]
    assert second["results"][0]["finding"]["metric"] == "two_sided_p_value"
    assert "No matching method guidance" in second["report"]["markdown"]


def test_invalid_chart_isolated_from_analysis():
    run = run_csv(SAMPLE, llm=Replay(chart='{"kind":"pie"}'),
                  measurement="salary", search=lambda q: [])
    assert run["figure"] is None and run["chart_reason"]
    assert run["report"]["claims"]


def test_no_measurements():
    model = Replay()
    run = run_csv(b"id,name\n1,Ann\n2,Bo", llm=model)
    assert not model.requests and not run["report"]["claims"]
    assert run["chart_reason"] and "Skipped analyses" in run["report"]["markdown"]


@pytest.mark.parametrize("options", [
    {"measurement": "employee_id"}, {"measurement": "private"},
    {"measurement": "missing"}, {"benchmark": 50},
    {"measurement": "salary", "benchmark": float("nan")},
])
def test_reject_before_model(options):
    model = Replay()
    with pytest.raises(ValueError):
        run_csv(SAMPLE, llm=model, **options)
    assert not model.requests


def test_overlapping_runs_do_not_share_evidence():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    ready = Barrier(2)

    def analyze_one(label, value):
        def search(query):
            ready.wait(timeout=15)
            return [{"source_id": "mean-01", "text": "Count recorded measurements."}]

        data = SAMPLE.replace(b"salary", label).replace(b"300", value)
        return run_csv(data, llm=Replay(), measurement=label.decode(), search=search)

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(analyze_one, b"salary", b"300")
        b = pool.submit(analyze_one, b"income", b"900")
        first, second = a.result(), b.result()
    assert first["run_id"] != second["run_id"]
    for run, label, excluded, average in [
        (first, "salary", "income", 200), (second, "income", "salary", 400),
    ]:
        assert run["figure"].axes[0].get_ylabel() == label
        assert run["results"][0]["finding"]["value"] == average
        assert "mean-01" in run["report"]["markdown"]
        assert excluded not in run["report"]["markdown"]


@pytest.mark.skipif(os.getenv("RUN_MINILM_TESTS") != "1", reason="Requires cached MiniLM")
def test_flow_with_rebuilt_index(tmp_path, monkeypatch):
    import knowledge_index
    from knowledge_extension import rebuild

    rebuild(tmp_path)
    load = knowledge_index.load_index
    monkeypatch.setattr(knowledge_index, "load_index", lambda: load(tmp_path))
    result = run_csv(SAMPLE, llm=Replay(), measurement="salary")
    assert "Method guidance from mean-01" in result["report"]["markdown"]


@pytest.mark.parametrize("data, target, benchmark, calls, kind", [
    (SAMPLE, "salary", None, 5, "scatter"),
    (b"cost\n5\n8\n11", "cost", 5, 3, "histogram"),
    (b"cost\n5\n5\n11", "cost", None, 5, "histogram"),
])
def test_demo_model_runs_with_and_without_profile_issues(data, target, benchmark, calls, kind):
    from demo_model import DemoModel
    from profiling import profile_dataframe

    model = DemoModel(profile_dataframe(parse_csv(data)), target, benchmark)
    result = run_csv(data, llm=model, measurement=target, benchmark=benchmark, search=lambda q: [])
    assert len(model.steps) == calls
    assert result["quality"]["status"] == ("accepted" if calls == 5 else "no_issues")
    assert result["chart"]["kind"] == kind
    assert result["results"][0]["finding"]["column"] == target
    assert result["report"]["status"] == "accepted"
