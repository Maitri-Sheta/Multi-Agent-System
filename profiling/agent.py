"""Ask one CrewAI agent to prioritize a real data quality issue."""

import json
import logging
import os
from collections.abc import Sequence
from contextvars import copy_context
from typing import TYPE_CHECKING, Literal, TypedDict

import pandas as pd

from . import Profile, profile_dataframe

if TYPE_CHECKING:
    from crewai import BaseLLM


class Recommendation(TypedDict):
    action: Literal["review_missing", "review_duplicates"]
    column: str | None
    affected: int


class ProfilingResult(TypedDict):
    profile: Profile
    status: Literal["accepted", "no_issues", "offline", "unavailable", "rejected"]
    recommendation: Recommendation | None


def _choices(profile: Profile) -> dict[str, Recommendation]:
    """The lookup table stays on the laptop, including all original headers."""
    options: dict[str, Recommendation] = {}
    if profile["duplicates"]:
        options["D"] = {
            "action": "review_duplicates",
            "column": None,
            "affected": profile["duplicates"],
        }
    for position, (name, count) in enumerate(profile["missing"].items(), start=1):
        if count:
            options[f"M{position}"] = {
                "action": "review_missing",
                "column": name,
                "affected": count,
            }
    return options


def _ask_agent(
    profile: Profile, options: dict[str, Recommendation], llm: "BaseLLM"
) -> str:
    from crewai import Agent
    from crewai.tools import tool
    from crewai_core.printer import set_suppress_console_output

    # A new tool per run prevents one upload from reusing another upload's evidence.
    facts = {
        "rows": profile["rows"],
        "issues": {
            key: {"action": item["action"], "affected": item["affected"]}
            for key, item in options.items()
        },
    }
    consulted = False

    @tool("profile_evidence")
    def profile_evidence() -> str:
        """Return the row count and available issue IDs with their affected counts."""
        nonlocal consulted
        consulted = True
        return json.dumps(facts)

    analyst = Agent(
        role="Data quality analyst",
        goal="Prioritize one supported data quality check before statistical analysis.",
        backstory="You flag potential data quality problems without altering records.",
        llm=llm,
        tools=[profile_evidence],
        allow_delegation=False,
        cache=False,
        max_iter=3,
        max_retry_limit=0,
        verbose=False,
    )
    # Keep UI panels out of a headless backend without silencing other sessions.
    context = copy_context()
    context.run(set_suppress_console_output, True)
    reply = context.run(
        analyst.kickoff,
        "Call profile_evidence once with no arguments. Compare the impact of missing "
        "values and repeated rows. Choose one issue to review first, favoring issues "
        "affecting more rows. Return only a JSON object with a single string field "
        'named "choice" containing one exact issue ID from the tool.'
    )
    return reply.raw if consulted and isinstance(reply.raw, str) else ""


def run_profiling_agent(
    frame: pd.DataFrame, *, id_columns: Sequence[str] = (), llm: "BaseLLM | None" = None
) -> ProfilingResult:
    """Compute the profile locally, then optionally ask Groq for one review priority."""
    profile = profile_dataframe(frame, id_columns=id_columns)
    options = _choices(profile)
    result: ProfilingResult = {"profile": profile, "status": "no_issues", "recommendation": None}
    if not options:
        return result
    if llm is None and not os.getenv("GROQ_API_KEY"):
        result["status"] = "offline"
        return result

    try:
        if llm is None:
            from crewai import LLM

            model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
            llm = LLM(model=f"groq/{model}", temperature=0, timeout=30, max_retries=1)
        reply = _ask_agent(profile, options, llm)
    except Exception as exc:
        # Providers raise different exception types. Never log prompts, keys or row data.
        logging.getLogger(__name__).warning("Profiling agent failed (%s)", type(exc).__name__)
        result["status"] = "unavailable"
        return result

    result["status"] = "rejected"
    try:
        # CrewAI may retain its final-answer prefix with native tool calling.
        answer = json.loads(reply.strip().removeprefix("Final Answer:").strip())
    except json.JSONDecodeError:
        return result
    if isinstance(answer, dict) and set(answer) == {"choice"}:
        choice = answer["choice"]
        if isinstance(choice, str) and choice in options:
            result["recommendation"] = options[choice]
            result["status"] = "accepted"
    return result
