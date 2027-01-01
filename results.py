"""F10: verify one run before exposing its figures and Markdown download."""

from copy import deepcopy
from math import isfinite

from scipy import stats

from profiling import profile_dataframe
from reporting import LABELS, build_statistical_report
from visualization import render_chart


def _check_calculation(frame, finding):
    """Repeat the two F04 calculations on the same non-missing observations."""
    values = frame[finding["column"]].dropna().to_numpy(dtype=float)
    if not len(values) or not all(map(isfinite, values)):
        raise ValueError("Expected finite measurements.")
    if finding["metric"] == "mean":
        value = values.mean()
    elif finding["metric"] == "two_sided_p_value":
        if values.min() == values.max():
            raise ValueError("A t-test requires nonzero variance.")
        test = stats.ttest_1samp(values, popmean=float(finding["benchmark"]))
        if test.statistic != finding["statistic"]:
            raise ValueError("The t statistic disagrees with the current data.")
        value = test.pvalue
    else:
        raise ValueError("Unsupported F04 calculation.")
    if float(value) != finding["value"]:
        raise ValueError("The finding value disagrees with the current data.")


def _check_report(results, profile, report):
    # F03 validates IDs, sample sizes, retrieved sources and skipped analyses.
    local = build_statistical_report(results, profile=profile)
    claims = report["claims"]
    status = report["status"]
    if status == "local":
        expected = local
    elif status == "fallback" and local["claims"]:
        if report["warnings"] not in (["agent_unavailable"], ["unsupported_causality"],
                                      ["invalid_plan"], ["unverified_finding_ids"]):
            raise ValueError("Unknown report fallback.")
        expected = local
        expected["warnings"] = report["warnings"]
        expected["markdown"] = local["markdown"].replace(
            "# Data insights\n\n",
            "# Data insights\n\nThe AI draft failed review. Showing verified statistics in input order.\n\n",
            1,
        )
    elif status == "accepted" and local["claims"]:
        # AI may reorder findings and pick an F03 label, never supply prose.
        by_id = {r["finding"]["id"]: r for r in results if r["finding"] is not None}
        ids = [claim["finding_id"] for claim in claims]
        if len(ids) != len(by_id) or set(ids) != set(by_id):
            raise ValueError("Expected one claim per verified finding.")
        ordered = [by_id[key] for key in ids] + [r for r in results if r["finding"] is None]
        expected = build_statistical_report(ordered, profile=profile)
        lines = expected["markdown"].split("\n")
        bullets = (i for i, line in enumerate(lines) if line.startswith("- "))
        for actual, canonical, item in zip(claims, expected["claims"], ordered):
            index = next(bullets)
            metric = item["finding"]["metric"]
            if actual != canonical and metric in LABELS:
                plain, technical = LABELS[metric]
                canonical["text"] = plain + canonical["text"][len(technical):]
                lines[index] = "- " + plain + lines[index][2 + len(technical):]
        expected["markdown"] = "\n".join(lines)
    else:
        raise ValueError("Invalid report status.")

    if claims != expected["claims"]:
        raise ValueError("Report claims disagree with verified findings.")
    if report["markdown"] != expected["markdown"] or report["warnings"] != expected["warnings"]:
        raise ValueError("Report download or warnings disagree with verified evidence.")


def prepare_results(frame, profile, results, report, chart_choices=()):
    """Accept current F01, F04, F03 and F02 outputs. Raise ValueError on mismatch.

    The caller owns session/run selection. No files, model calls or shared cache.
    """
    try:
        if profile_dataframe(frame, id_columns=profile["identifiers"]) != profile:
            raise ValueError("Profile disagrees with the current data.")
        if not isinstance(results, (list, tuple)) or not isinstance(report, dict):
            raise ValueError("Expected F04 results and an F03 report.")
        if not isinstance(report["claims"], list):
            raise ValueError("Expected a list of report claims.")
        _check_report(results, profile, report)
        findings = [r["finding"] for r in results if r["finding"] is not None]
        for finding in findings:
            _check_calculation(frame, finding)
        figures = [render_chart(frame, profile, choice) for choice in chart_choices]
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Incomplete or malformed run evidence.") from exc

    return {
        "findings": deepcopy(findings),
        "figures": figures,
        "download": report["markdown"].encode("utf-8"),
        "status": report["status"],
        "warnings": list(report["warnings"]),
    }
