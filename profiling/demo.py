"""Replay one synthetic F01 example, or explicitly opt into a live Groq call."""

import argparse
from io import StringIO
import json
import os
from pathlib import Path

from dotenv import dotenv_values
import pandas as pd

if __name__ == "__main__":
    os.environ["CREWAI_TRACING_ENABLED"] = "false"
    os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
    os.environ["CREWAI_DISABLE_VERSION_CHECK"] = "true"
    os.environ["OTEL_SDK_DISABLED"] = "true"
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

from crewai import BaseLLM

from .agent import run_profiling_agent


class ScriptedModel(BaseLLM):
    """Replay the tool request and a fixed answer. No model inference takes place."""

    def __init__(self, answer: str):
        super().__init__(model="offline-test")
        self.answer = answer
        self.requests = []

    def supports_function_calling(self):
        return False

    def call(self, messages, **kwargs):
        self.requests.append(str(messages))
        if len(self.requests) == 1:
            return "Thought: Read the profile.\nAction: profile_evidence\nAction Input: {}"
        return "Final Answer: " + self.answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groq", action="store_true", help="Send the synthetic summary to Groq")
    args = parser.parse_args()
    if args.groq:
        settings = dotenv_values(Path(__file__).resolve().parents[1] / ".env", interpolate=False)
        for name in ("GROQ_API_KEY", "GROQ_MODEL"):
            if settings.get(name) and not os.getenv(name):
                os.environ[name] = settings[name]
        if not os.getenv("GROQ_API_KEY", "").strip():
            parser.error("Set GROQ_API_KEY in the project .env or omit --groq for the offline lesson.")

    csv = "employee_id,years,salary\n1,1,100\n2,2,200\n3,3,300\n4,4,\n"
    print("1. Read four synthetic records. Which column is an identifier?")
    print(csv)
    model = None if args.groq else ScriptedModel('{"choice":"M3"}')
    print("Mode:", "live Groq" if args.groq else "offline replay with a scripted model")
    result = run_profiling_agent(pd.read_csv(StringIO(csv)), llm=model)
    print("2. Pandas produced the profile for F02 and F04.")
    print(json.dumps(result["profile"], indent=2))
    print("3. The tool uses M3 for a missing value in column three.")
    if model is not None:
        print("Scripted response:", model.answer)
    print("4. Python checks the selected ID and looks up the original facts.")
    print("Status:", result["status"])
    print("Recommendation:", json.dumps(result["recommendation"]))
    if result["status"] != "accepted":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
