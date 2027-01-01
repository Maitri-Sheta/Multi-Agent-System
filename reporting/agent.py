"""The model controls ordering and phrasing choices only."""

import json
import os
from contextvars import copy_context
from pathlib import Path

from dotenv import dotenv_values


def request_plan(summary, llm):
    from crewai import Agent, LLM
    from crewai_core.printer import set_suppress_console_output

    if llm is None:
        settings = dotenv_values(Path(__file__).resolve().parents[1] / ".env", interpolate=False)
        key = os.getenv("GROQ_API_KEY") or settings.get("GROQ_API_KEY")
        if not key:
            raise ValueError("Missing Groq credentials")
        model = os.getenv("GROQ_MODEL") or settings.get("GROQ_MODEL") or "qwen/qwen3.8-27b"
        llm = LLM(model=f"groq/{model}", api_key=key, temperature=0, timeout=30, max_retries=1)

    editor = Agent(
        role="Statistical report editor",
        goal="Arrange verified findings into a readable report for a general audience.",
        backstory="You group related evidence and avoid unsupported explanations.",
        llm=llm, allow_delegation=False, cache=False, max_iter=2, max_retry_limit=0,
        verbose=False,
    )
    prompt = (
        "Group findings by column. Lead with a typical value before extremes or spread. "
        "Choose plain or technical wording for each. Include each supplied ID exactly once. "
        "Return ONLY JSON in this format: "
        '{"order":[{"id":"F1","style":"plain"}]}. '
        "Do not add prose, numbers, causes or extra keys. Evidence follows.\n"
        + json.dumps(summary, allow_nan=False)
    )
    context = copy_context()
    context.run(set_suppress_console_output, True)
    return context.run(editor.kickoff, prompt).raw
