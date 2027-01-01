"""Deterministic model replies for learning the F09 workflow without a provider."""

import json

from crewai import BaseLLM


class DemoModel(BaseLLM):
    """One scripted conversation per run. Keep stage names, never prompt contents."""

    def __init__(self, profile, measurement, benchmark):
        super().__init__(model="offline-demo")
        self.steps = []
        self._answers = iter(self._script(profile, measurement, benchmark))

    @staticmethod
    def _script(profile, measurement, benchmark):
        issues = {"D": profile["duplicates"]}
        for i, count in enumerate(profile["missing"].values(), 1):
            issues[f"M{i}"] = count
        choice = max(issues, key=issues.get)
        if issues[choice]:
            yield "Profile · request evidence", "Thought: Read the profile.\nAction: profile_evidence\nAction Input: {}"
            yield "Profile · select issue", "Final Answer: " + json.dumps({"choice": choice})

        columns = profile["numeric"]
        if not columns:
            return
        target = f"C{columns.index(measurement) + 1}"
        chart = {"kind": "histogram", "x": target}
        if len(columns) > 1:
            chart = {"kind": "scatter", "x": "C2" if target == "C1" else "C1", "y": target}
        yield "Visualization · select chart", "Final Answer: " + json.dumps(chart)
        method = "mean" if benchmark is None else "ttest_1samp"
        yield "Statistics · select method", "Final Answer: " + json.dumps({"method": method, "column": target})
        yield "Reporting · arrange finding", 'Final Answer: {"order":[{"id":"F1","style":"plain"}]}'

    def supports_function_calling(self):
        return False

    def call(self, messages, **kwargs):
        label, answer = next(self._answers)
        self.steps.append(label)
        return answer
