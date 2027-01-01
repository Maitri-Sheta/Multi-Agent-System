# F03 · From evidence to Markdown

Run both examples from the project root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m reporting.demo
.\.venv\Scripts\python.exe -m reporting.demo --groq
.\.venv\Scripts\python.exe -m pytest -q tests/test_reporting.py
```

The first run uses the original order. The second uses the local Groq key and
asks an editor to organize two synthetic findings. Compare which statistic
comes first and which words change. The amounts and observation counts must
stay identical. Each live run uses Groq quota.

## Follow the model decision

1. [The demo](demo.py) passes maximum 300 first and mean 200 second. The
   profile contains four records, including one missing salary.
2. [The report builder](__init__.py) verifies the input shape and checks
   that each statistic covers three observed salaries. It creates temporary
   labels F1 and F2 for the two findings. These are local to this report.
3. [The CrewAI editor](agent.py) receives only column aliases, finding aliases,
   metrics, values and sample sizes. The prompt asks it to group related
   findings and lead with a typical value. An acceptable plan is

   ```json
   {"order":[{"id":"F2","style":"plain"},{"id":"F1","style":"plain"}]}
   ```

4. Python checks that each finding appears exactly once. It looks up F2,
   selects the plain label for mean and produces “Average salary was 200
   across 3 observations.” The original finding ID m1 travels with that claim.
   Model-written prose cannot enter the report. Extra fields, invented IDs
   or missing results trigger a local report with a warning. The causal
   phrase detector labels common violations. The strict plan schema blocks
   free text even when the detector misses a phrase.

## F04 input and F10 output

```python
from reporting import build_report

report = build_report(findings, profile=profile, use_groq=True)
markdown_bytes = report["markdown"].encode("utf-8")
```

Pass a list of verified findings in the [shared format](../ARCHITECTURE.md).
Use a unique id, a column, metric, finite value, positive integer n and
source_ids (an empty list when unavailable). Supported single-column metrics
are mean, median, min, max, std and two_sided_p_value. The latter requires
a finite benchmark and t statistic (fields `benchmark` and `statistic`),
at least two observations and a p-value from zero to one inclusive.
The optional profile is for statistics
using all non-missing values in that column. Always pass it when applicable.
F04 must verify the values and references. F03 cannot recompute a mean from
counts alone. Pairwise tests and subgroup summaries need a separate contract.

For complete F04 results, call `build_statistical_report(results, profile=profile)`.
It includes skipped analyses in a separate Markdown section and sends only
verified findings to report planning. Use `make_finding_id(run_id, column, benchmark)`
from statistical_agent for stable IDs. Omit the benchmark for means.

Use claims for the dashboard and markdown_bytes for the download. Status is
local by default, accepted for a validated plan or fallback for a failed
draft. Show warnings during review. Invalid evidence raises ValueError before
inference. No report is written to shared storage.

Try changing n from 3 to 4 in a copy of the example. Predict whether the
agent will run, then check the validation test in
[test_reporting.py](../tests/test_reporting.py).
