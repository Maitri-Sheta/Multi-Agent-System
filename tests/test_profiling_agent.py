"""Exercise the real CrewAI agent and tool, replacing only the network model."""

import json
import os

import pandas as pd
import pytest

os.environ["CREWAI_TRACING_ENABLED"] = "false"
os.environ["CREWAI_DISABLE_VERSION_CHECK"] = "true"
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

from profiling import profile_dataframe
from profiling.agent import run_profiling_agent
from profiling.demo import ScriptedModel


@pytest.fixture
def frame():
    return pd.DataFrame({
        "private-header": ["private-value", "private-value", "other"],
        "income": [None, None, 912345],
    })


def test_grounded_recommendation_uses_the_real_tool(frame):
    model = ScriptedModel('{"choice":"M2"}')
    result = run_profiling_agent(frame, llm=model)
    assert result["profile"] == profile_dataframe(frame)
    assert result["status"] == "accepted"
    assert result["recommendation"] == {
        "action": "review_missing", "column": "income", "affected": 2
    }
    assert len(model.requests) == 2
    assert "M2" in model.requests[1]
    for text in model.requests:
        assert all(token not in text for token in ["private-header", "private-value", "income", "912345"])
    json.dumps(result, allow_nan=False)


def test_agent_can_prioritize_a_different_real_issue(frame):
    result = run_profiling_agent(frame, llm=ScriptedModel('{"choice":"D"}'))
    assert result["recommendation"] == {
        "action": "review_duplicates", "column": None, "affected": 1
    }


@pytest.mark.parametrize("answer", [
    "data looks good", '{"choice":"M1"}', '{"choice":"M2","affected":900}', '{"choice":[]}'
])
def test_reject_unsubstantiated_output(frame, answer):
    result = run_profiling_agent(frame, llm=ScriptedModel(answer))
    assert result == {"profile": profile_dataframe(frame), "status": "rejected", "recommendation": None}


def test_local_mode_works_without_credentials(monkeypatch, frame):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    result = run_profiling_agent(frame)
    assert result == {"profile": profile_dataframe(frame), "status": "offline", "recommendation": None}


def test_clean_data_skips_model():
    model = ScriptedModel('{"choice":"D"}')
    result = run_profiling_agent(pd.DataFrame({"x": [1, 2]}), llm=model)
    assert result["status"] == "no_issues"
    assert result["recommendation"] is None
    assert not model.requests


def test_a_guess_without_consulting_the_tool_is_rejected(frame):
    class Guesser(ScriptedModel):
        def call(self, messages, **kwargs):
            return 'Final Answer: {"choice":"M2"}'

    result = run_profiling_agent(frame, llm=Guesser(""))
    assert result["status"] == "rejected"
    assert result["recommendation"] is None


def test_provider_failure_preserves_profile(monkeypatch, frame, caplog):
    def timeout(*args):
        raise TimeoutError("private error")

    monkeypatch.setattr("profiling.agent._ask_agent", timeout)
    result = run_profiling_agent(frame, llm=ScriptedModel(""))
    assert result == {"profile": profile_dataframe(frame), "status": "unavailable", "recommendation": None}
    assert "private error" not in caplog.text


@pytest.mark.parametrize("prefix", ["", "Final Answer: "])
def test_groq_routing_without_a_live_request(monkeypatch, frame, prefix):
    import litellm

    sent = []

    def fake_completion(**params):
        sent.append(params["model"])
        if len(sent) == 1 and params.get("tools"):
            return litellm.ModelResponse(choices=[{
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": [{
                    "type": "function", "id": "call_1",
                    "function": {"name": "profile_evidence", "arguments": "{}"},
                }]},
            }])
        text = (
            "Thought: Read the profile.\nAction: profile_evidence\nAction Input: {}"
            if len(sent) == 1 else prefix + '{"choice":"M2"}'
        )
        return litellm.ModelResponse(choices=[{
            "finish_reason": "stop", "message": {"role": "assistant", "content": text}
        }])

    monkeypatch.setenv("GROQ_API_KEY", "synthetic-test-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.setattr(litellm, "completion", fake_completion)
    result = run_profiling_agent(frame)
    assert sent == ["groq/qwen/qwen3.8-27b"] * 2
    assert result["status"] == "accepted"
    assert result["recommendation"]["column"] == "income"

def test_two_runs_resolve_the_same_alias_independently(frame):
    other = pd.DataFrame({"year": [2025, 2026], "rating": [7, None]})
    first = run_profiling_agent(frame, llm=ScriptedModel('{"choice":"M2"}'))
    second = run_profiling_agent(other, llm=ScriptedModel('{"choice":"M2"}'))
    assert first["recommendation"]["column"] == "income"
    assert second["recommendation"] == {
        "action": "review_missing", "column": "rating", "affected": 1
    }


@pytest.mark.parametrize("inherited", ["", "synthetic-shell-value"])
def test_live_demo_reads_project_env_without_printing_key(monkeypatch, tmp_path, capsys, inherited):
    import sys
    from profiling import demo

    monkeypatch.setattr(demo, "__file__", str(tmp_path / "profiling" / "demo.py"))
    (tmp_path / ".env").write_text("GROQ_API_KEY=synthetic-local-value\n", encoding="utf-8")
    monkeypatch.setenv("GROQ_API_KEY", inherited)
    monkeypatch.setattr(sys, "argv", ["profiling.demo", "--groq"])

    def check_key(data, *, llm):
        assert llm is None
        assert os.getenv("GROQ_API_KEY") == (inherited or "synthetic-local-value")
        return {"status": "accepted", "profile": profile_dataframe(data), "recommendation": None}

    monkeypatch.setattr(demo, "run_profiling_agent", check_key)
    demo.main()
    captured = capsys.readouterr()
    assert (inherited or "synthetic-local-value") not in captured.out + captured.err
