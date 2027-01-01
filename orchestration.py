"""F09. One CrewAI Flow per upload. Only curated guidance may be shared."""

import csv
import io
import json
import math
import os
from contextvars import copy_context
from pathlib import Path
from uuid import uuid4

import pandas as pd
from dotenv import dotenv_values

from profiling.agent import run_profiling_agent
from reporting import build_statistical_report
from retrieval import search_index
from run_binding import provenance
from statistical_agent import analyze, make_finding_id
from visualization import choose_chart, prepare_chart, render_chart

# Set before importing CrewAI, including when launched by Streamlit.
os.environ["CREWAI_TRACING_ENABLED"] = "false"
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_DISABLE_VERSION_CHECK"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

from crewai import Agent, LLM
from crewai.flow import Flow, listen, start
from crewai_core.printer import set_suppress_console_output
from pydantic import PrivateAttr


def parse_csv(data: bytes) -> pd.DataFrame:
    """Validate shape before pandas can rename duplicate headers or infer an index."""
    if not isinstance(data, bytes) or not 0 < len(data) <= 5_000_000 or b"\0" in data:
        raise ValueError("Choose a nonempty UTF-8 CSV up to 5 MB.")
    try:
        text = data.decode("utf-8-sig")
        rows = csv.reader(io.StringIO(text, newline=""), strict=True)
        headers = next(rows, [])
        if not 1 <= len(headers) <= 100 or len(set(headers)) != len(headers) or any(
            not h.strip() or not h.isprintable() or len(h) > 150 for h in headers
        ):
            raise ValueError("Use 1–100 unique, printable column names up to 150 characters.")
        count = 0
        for row in rows:
            if not row:
                continue
            count += 1
            if len(row) != len(headers) or count > 50_000:
                raise ValueError("Use at most 50,000 rows with the same width as the header.")
        if not count:
            raise ValueError("Include at least one data row.")
        frame = pd.read_csv(io.StringIO(text), skip_blank_lines=True)
    except (UnicodeError, csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError):
        raise ValueError("Cannot read this UTF-8 CSV. Check its quoting and encoding.") from None
    if list(frame) != headers or len(frame) != count:
        raise ValueError("CSV structure changed during parsing.")
    return frame


def groq_model():
    """Explicit live opt-in. Create a separate model for each run."""
    settings = dotenv_values(Path(__file__).with_name(".env"), interpolate=False)
    key = os.getenv("GROQ_API_KEY") or settings.get("GROQ_API_KEY")
    if not key:
        raise ValueError("Configure GROQ_API_KEY for live analysis.")
    model = os.getenv("GROQ_MODEL") or settings.get("GROQ_MODEL") or "qwen/qwen3.8-27b"
    return LLM(model=f"groq/{model}", api_key=key, temperature=0, timeout=30, max_retries=1)


def local_guidance(query):
    from knowledge_index import embed, load_encoder, load_index

    index = load_index()
    encoder = load_encoder(offline=True)
    return search_index(index, lambda texts: embed(encoder, texts), query)


def _decision(role, goal, llm, prompt):
    agent = Agent(role=role, goal=goal, backstory="You select only supported options from metadata.",
                  llm=llm, allow_delegation=False, cache=False, verbose=False,
                  max_iter=2, max_retry_limit=0)
    return agent.kickoff(prompt).raw.strip().removeprefix("Final Answer:").strip()


class AnalysisFlow(Flow):
    """Listeners receive completion signals. Uploads never enter serialized Flow state."""

    _frame: pd.DataFrame = PrivateAttr()
    _llm: object = PrivateAttr()
    _search: object = PrivateAttr()
    _target: str | None = PrivateAttr(default=None)
    _benchmark: float | None = PrivateAttr(default=None)
    _aliases: dict = PrivateAttr(default_factory=dict)
    _result: dict = PrivateAttr(default_factory=dict)
    _defer_chart: bool = PrivateAttr(default=False)

    @start()
    def profile_upload(self):
        quality = run_profiling_agent(self._frame, llm=self._llm)
        profile = quality["profile"]
        self._result.update(profile=profile, quality=quality)
        self._aliases = {f"C{i}": col for i, col in enumerate(profile["numeric"], 1)}

    @listen(profile_upload)
    def select_chart(self):
        if not self._aliases:
            self._result["chart_reason"] = "No numeric measurements available."
            return
        metadata = {"numeric": list(self._aliases), "identifiers": []}

        def ask(prompt):
            return _decision("Chart selector", "Choose a histogram or scatter plot.", self._llm, prompt)

        try:
            selected = choose_chart(metadata, ask)
        except Exception:
            self._result["chart_reason"] = "Chart recommendation unavailable or invalid."
            return
        choice = {k: v if k == "kind" else self._aliases[v] for k, v in selected.items()}
        try:
            if self._defer_chart:
                prepare_chart(self._frame, self._result["profile"], choice)
                figure = None  # F10 renders once, after verifying the entire run.
            else:
                figure = render_chart(self._frame, self._result["profile"], choice)
        except (ValueError, OverflowError):
            self._result["chart_reason"] = "No usable values for the selected chart."
            return
        self._result.update(chart=choice, figure=figure)

    @listen(select_chart)
    def calculate(self):
        profile = self._result["profile"]
        if not self._aliases:
            self._result["results"] = [{"finding": None, "skip_reason": "No eligible numeric measurements."}]
            return
        target = self._target or next(iter(self._aliases.values()))

        def ask(prompt):
            # F04 gets the real column locally. Only its alias crosses the model boundary.
            prefix, payload = prompt.split("{", 1)
            metadata = json.loads("{" + payload)
            alias = next(key for key, name in self._aliases.items() if name == target)
            metadata["columns"] = [alias]
            answer = _decision("Statistical analyst", "Select the requested supported statistic.",
                               self._llm, prefix + json.dumps(metadata))
            choice = json.loads(answer)
            if not isinstance(choice, dict) or choice.get("column") != alias:
                return "{}"
            return json.dumps({**choice, "column": target})

        options = {} if self._benchmark is None else {
            "benchmark": self._benchmark, "benchmark_column": target,
        }
        result = analyze(self._frame, {**profile, "numeric": [target]}, ask,
                         finding_id=make_finding_id(self._result["run_id"], target, self._benchmark),
                         search=self._search, **options)
        self._result["results"] = [result]

    @listen(calculate)
    def write_report(self):
        self._result["report"] = build_statistical_report(
            self._result["results"], profile=self._result["profile"], llm=self._llm
        )

    def execute(self, frame, llm, search, target, benchmark, defer_chart=False):
        self._defer_chart = defer_chart
        self._frame, self._llm, self._search = frame, llm, search
        self._target, self._benchmark = target, benchmark
        self._result = dict(run_id=uuid4().hex, chart=None, figure=None, chart_reason=None)
        context = copy_context()
        context.run(set_suppress_console_output, True)
        context.run(self.kickoff)
        if "report" not in self._result:
            raise RuntimeError("Analysis did not complete.")
        run = self._result
        charts = [] if run["chart"] is None else [run["chart"]]
        run["report"]["_origin"] = provenance(
            run["run_id"], frame, run["profile"], run["results"], run["report"], charts
        )
        return run


def run_csv(data: bytes, *, llm, measurement=None, benchmark=None, search=local_guidance,
            defer_chart=False):
    """Return run_id, profile, quality, chart, figure, chart_reason, results and report."""
    from profiling import profile_dataframe

    frame = parse_csv(data)
    if llm is None:
        raise ValueError("Supply a model for this run.")
    if measurement is not None and measurement not in profile_dataframe(frame)["numeric"]:
        raise ValueError("Choose a numeric measurement from this upload.")
    if benchmark is not None and (
        measurement is None or type(benchmark) not in (float, int) or not math.isfinite(benchmark)
    ):
        raise ValueError("Supply a measurement and finite benchmark.")
    flow = AnalysisFlow(tracing=False, suppress_flow_events=True)
    return flow.execute(frame, llm, search, measurement, benchmark, defer_chart)
