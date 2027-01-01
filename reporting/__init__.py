"""F03: select a narrative, then render it using only verified F04 values."""

import json
import re
from html import escape
from math import isfinite
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Finding(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    id: str = Field(pattern=r"^[\w.-]+$")
    column: str = Field(min_length=1)
    metric: Literal["mean", "median", "min", "max", "std"]
    value: int | float
    n: int = Field(gt=0)
    source_ids: list[str]


class Selection(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    id: str
    style: Literal["plain", "technical"]


class Plan(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    order: list[Selection]


LABELS = {
    "mean": ("Average", "Mean"),
    "median": ("Middle value of", "Median"),
    "min": ("Lowest recorded", "Minimum"),
    "max": ("Highest recorded", "Maximum"),
    "std": ("Standard deviation of", "Standard deviation of"),
}


def _markdown(text):
    """Keep user-controlled column names as text, even inside Markdown lists."""
    return re.sub(r"([\\\x60*_[\]{}()!|$~])", r"\\\1", escape(text, quote=False))


def _plan(facts, llm):
    from .agent import request_plan

    # Neither dataset labels, original finding IDs nor citations enter the prompt.
    columns = {}
    summary = []
    for alias, f in facts.items():
        label = columns.setdefault(f.column, f"C{len(columns) + 1}")
        summary.append({"id": alias, "column": label, "metric": f.metric,
                        "value": f.value, "n": f.n})
    try:
        raw = request_plan(summary, llm)
    except Exception:
        return None, "agent_unavailable"
    try:
        plan = Plan.model_validate_json(raw.strip().removeprefix("Final Answer:").strip())
    except (ValueError, AttributeError):
        if isinstance(raw, str) and re.search(r"\b(caus\w*|drives?|leads? to|led to|because|due to|results? in)\b", raw, re.I):
            return None, "unsupported_causality"
        return None, "invalid_plan"
    if len(plan.order) != len(facts) or {item.id for item in plan.order} != set(facts):
        return None, "unverified_finding_ids"
    return plan.order, None


def build_report(findings, *, profile=None, llm=None, use_groq=False):
    """Return F10 claims, Markdown, status and warnings. Network access is opt-in."""
    facts = {}
    ids = set()
    for item in findings:
        f = Finding.model_validate(item)
        if f.id in ids or (isinstance(f.value, float) and not isfinite(f.value)) or not f.column.strip() or not f.column.isprintable():
            raise ValueError("Expected unique IDs, printable column names and finite statistics.")
        if any(not re.fullmatch(r"[\w.-]+", source) for source in f.source_ids):
            raise ValueError("Invalid source ID.")
        if profile is not None:
            if f.column not in profile["numeric"] or f.column in profile["identifiers"]:
                raise ValueError("Finding must describe a measurement in this profile.")
            if f.n != profile["rows"] - profile["missing"][f.column]:
                raise ValueError("Sample size disagrees with the non-missing count.")
        ids.add(f.id)
        facts[f"F{len(facts) + 1}"] = f

    warnings = []
    order = None
    if facts and (llm is not None or use_groq):
        order, warning = _plan(facts, llm)
        if warning:
            warnings.append(warning)
    status = "accepted" if order else "fallback" if warnings else "local"
    if not order:
        order = [Selection(id=key, style="technical") for key in facts]

    claims = []
    lines = ["# Data insights", ""]
    if not facts:
        lines.append("No verified findings were supplied.")
    if warnings:
        lines.extend(["The AI draft failed review. Showing verified statistics in input order.", ""])
    for entry in order:
        f = facts[entry.id]
        label = LABELS[f.metric][int(entry.style == "technical")]
        noun = "observation" if f.n == 1 else "observations"
        text = f"{label} {f.column} was {f.value} across {f.n} {noun}."
        claims.append({"finding_id": f.id, "text": text})
        lines.append(f"- {_markdown(text)} (finding {_markdown(f.id)})")
        if profile is not None and profile["missing"][f.column]:
            missing = profile["missing"][f.column]
            word = "value" if missing == 1 else "values"
            lines.append(f"  - Excluded {missing} missing {word}.")
        if f.source_ids:
            lines.append("  - Method guidance from " + ", ".join(map(_markdown, f.source_ids)))
        else:
            lines.append("  - No method reference supplied.")
    if facts:
        lines.extend(["", "These statistics describe the recorded observations. "
                      "They do not establish cause and effect."])
    return {"claims": claims, "markdown": "\n".join(lines) + "\n",
            "status": status, "warnings": warnings}
