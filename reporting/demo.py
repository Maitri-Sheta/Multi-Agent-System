"""Demonstrate the F04 contract with synthetic findings only."""

import argparse
import os

from reporting import build_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groq", action="store_true", help="Ask Groq to plan the report")
    args = parser.parse_args()
    os.environ["CREWAI_TRACING_ENABLED"] = "false"
    os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
    os.environ["CREWAI_DISABLE_VERSION_CHECK"] = "true"
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

    # F04 will supply these findings during integration.
    sample = [
        {"id": "max1", "column": "salary", "metric": "max", "value": 300,
         "n": 3, "source_ids": []},
        {"id": "m1", "column": "salary", "metric": "mean", "value": 200,
         "n": 3, "source_ids": ["mean-01"]},
    ]
    profile = {"rows": 4, "duplicates": 0, "numeric": ["years", "salary"],
               "identifiers": ["employee_id"], "missing": {"employee_id": 0, "years": 0, "salary": 1}}
    report = build_report(sample, profile=profile, use_groq=args.groq)
    print(report["markdown"], end="")
    print("Status:", report["status"], *report["warnings"])
    if args.groq and report["status"] != "accepted":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
