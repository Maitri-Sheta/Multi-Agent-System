# F01 · Data profiling

What can an analyst trust before choosing a chart? The five fields in the
[shared profile](../ARCHITECTURE.md) are reproducible Pandas results. A
separate CrewAI agent can suggest which data quality issue to investigate first.

## Run the lesson

From the repository root in PowerShell, use the existing virtual environment.
On a fresh machine with Python 3.12 and uv, first run `uv venv --python 3.12 .venv`
and `uv pip install -r profiling/requirements.txt`.

```powershell
.\.venv\Scripts\python.exe -m profiling.demo
.\.venv\Scripts\python.exe -m pytest -q tests/test_profiling.py tests/test_profiling_agent.py
```

The default demo runs CrewAI with a scripted reply. It needs no key and does
no model inference. To try real inference on this synthetic example, set
`GROQ_API_KEY` in the project root `.env` file or your shell and run
`.\.venv\Scripts\python.exe -m profiling.demo --groq`. Keep the key out of
chat, Git and logs. Existing shell settings take precedence. Set `GROQ_MODEL` to a model ID from your Groq account to
override the default. The adapter supplies the `groq/` routing prefix.

## Follow one decision

| employee_id | years | salary |
| ---: | ---: | ---: |
| 1 | 1 | 100 |
| 2 | 2 | 200 |
| 3 | 3 | 300 |
| 4 | 4 | missing |

1. **Measure in Python.** In [profile_dataframe](./__init__.py), `isna().sum()`
   counts missing cells per column. `duplicated().sum()` counts full-row
   repeats after the first occurrence. The function neither fills nor drops
   records. One of four salaries is missing. Only three points have both
   coordinates for Maitri's scatter plot.
2. **Separate identifiers from measurements.** Both `employee_id` and `years`
   contain four distinct numbers. A unique value alone cannot tell us whether
   averaging a column makes sense. The ID naming rule excludes `employee_id`.
   For a custom identifier such as `badge_number`, explicitly pass
   `id_columns=["badge_number"]`. Booleans and numeric-looking text are
   excluded from measurements. Missing values follow Pandas semantics, so
   whitespace-only strings in an existing DataFrame count as text.
3. **Give the agent a tool.** In [_ask_agent](./agent.py), the role and goal
   describe the decision. The prompt asks for a tool call. CrewAI invokes
   the registered Python function locally and gives its result back to the
   model. The tool's entire dataset payload for this example is

   ```json
   {"rows":4,"issues":{"M3":{"action":"review_missing","affected":1}}}
   ```

   M3 means the third column has missing values. D denotes repeated rows.
   This step sends no raw records or column names. Aggregate counts still
   carry information, so use the local function for sensitive datasets.
4. **Validate the choice.** The model can return `{"choice":"M3"}`.
   Python checks that the tool ran and the selected issue exists in this
   run's lookup table. Python supplies the label `salary` and count `1`.
   A guessed M2, a new count or an extra field fails validation. Only the
   review priority depends on the model. The data stays unchanged.

With one problem there is only one valid selection. To see a real choice,
read the two-issue fixture in [the agent tests](../tests/test_profiling_agent.py).
Compare selecting M2 with selecting D. Both are supported. Validation confirms that an issue exists. Deciding which issue matters most
still requires judgment.

## Handoff to F02 and F04

```python
from profiling import profile_dataframe
from profiling.agent import run_profiling_agent

profile = profile_dataframe(frame)  # Local only, no API call.
# Alternatively, when a recommendation is wanted, run this once.
result = run_profiling_agent(frame)
profile = result["profile"]  # Pass this five-field dictionary to F02 and F04.
```

The input is a nonempty, parsed CSV DataFrame with unique, nonblank string
headers. The profile preserves column order and uses plain JSON values.
Do not pass the entire agent result to a function expecting the profile.

| Status | Meaning |
| --- | --- |
| accepted | The agent consulted the tool and chose a supported issue. |
| no_issues | No nulls or duplicate rows detected. The model was skipped. |
| offline | An issue exists but there is no Groq key or supplied model. |
| unavailable | The model or agent failed. |
| rejected | The answer lacked tool evidence or violated the output contract. |

Only `accepted` includes a recommendation. All five statuses preserve the
profile. Invalid input fails before the model can be called.

## Try predicting the result

Append a copy of the last row. Predict the counts before running the profiler.
There should be five rows, one repeated row and two missing salaries.
M3 and D are now both valid. The number of complete chart points stays at three.
