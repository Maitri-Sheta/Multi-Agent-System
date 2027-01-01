"""F03: select a narrative, then render it using only verified F04 values."""

import json
import re
from html import escape
from math import isfinite
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator


class Finding(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    id: str = Field(pattern=r"^[\w.-]+$")
    column: str = Field(min_length=1)
    metric: Literal["mean", "median", "min", "max", "std", "two_sided_p_value"]
    value: int | float
    n: int = Field(gt=0)
    source_ids: list[str]
    benchmark: FiniteFloat | None = None
    statistic: FiniteFloat | None = None

    @model_validator(mode="after")
    def check_comparison(self):
        if self.metric == "two_sided_p_value":
            if self.benchmark is None or self.statistic is None or self.n < 2 or not 0 <= self.value <= 1:
                raise ValueError("Expected a benchmark, t statistic, at least two observations and a valid p-value.")
        elif self.benchmark is not None or self.statistic is not None:
            raise ValueError("Comparison fields require a two-sided p-value.")
        return self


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
    return _render_report(findings, profile, llm, use_groq, {})


def _render_report(findings, profile, llm, use_groq, guidance_reasons):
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
        noun = "observation" if f.n == 1 else "observations"
        if f.metric == "two_sided_p_value":
            text = (f"The one-sample t-test for {f.column} against a mean of {f.benchmark} "
                    f"used {f.n} observations and gave t = {f.statistic} and a two-sided p-value of {f.value}.")
        else:
            label = LABELS[f.metric][int(entry.style == "technical")]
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
            lines.append("  - " + guidance_reasons.get(f.id, "No method reference supplied."))
    if facts:
        lines.extend(["", "These statistics describe the recorded observations. "
                      "They do not establish cause and effect."])
    return {"claims": claims, "markdown": "\n".join(lines) + "\n",
            "status": status, "warnings": warnings}


def build_statistical_report(results, *, profile, llm=None, use_groq=False):
    """Keep F04 skips out of the model input and verified claims."""
    findings, reasons = [], []
    guidance_reasons = {}
    for result in results:
        if result["finding"] is None:
            reason = result["skip_reason"]
            if not isinstance(reason, str) or not reason.strip() or not reason.isprintable():
                raise ValueError("Expected a printable reason for each skipped analysis.")
            reasons.append(reason)
        else:
            finding = result["finding"]
            note = result.get("guidance")
            reason = result.get("guidance_reason")
            if note is not None and (
                not isinstance(note, dict) or not note.get("source_id")
                or finding["source_ids"] != [note["source_id"]] or reason
            ):
                raise ValueError("Finding disagrees with retrieved guidance.")
            # Only show known search outcomes. Never copy exception text into Markdown.
            if reason in ("No matching method guidance found.", "Method guidance search unavailable."):
                if finding["source_ids"]:
                    raise ValueError("Missing guidance cannot support a citation.")
                guidance_reasons[finding["id"]] = reason
            findings.append(finding)
    report = _render_report(findings, profile, llm, use_groq, guidance_reasons)
    if reasons:
        report["markdown"] += "\n## Skipped analyses\n\n"
        report["markdown"] += "".join(f"- {_markdown(reason)}\n" for reason in reasons)
    return report
