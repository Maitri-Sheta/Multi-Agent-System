# AI Insight Agent

Upload a CSV, choose a measurement, and follow a statistic from its source rows to a downloadable Markdown report. A four-agent CrewAI workflow selects a data-quality issue, a chart, a statistical method, and a report plan. Python checks each decision and calculates the numbers.

**Try the same-mean demo.** Both [salary file A](examples/A/salaries.csv) and [salary file B](examples/B/salaries.csv) average 200. Replace A with B and the chart changes, the old download disappears, and the next report gets a new finding ID. [Run the five-minute demo](docs/DEMO.md).

## Run locally

The tested setup uses Python 3.12, [uv](https://docs.astral.sh/uv/), and a CPU. Run these commands in PowerShell from the repository root. The first setup needs internet access for dependencies and the MiniLM model.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe --torch-backend cpu -r requirements.txt
.\.venv\Scripts\python.exe -m knowledge_index
.\.venv\Scripts\python.exe -m knowledge_extension
.\.venv\Scripts\python.exe -m streamlit run orchestration_ui.py --server.address 127.0.0.1 --server.port 8512
```

Open [the local app](http://127.0.0.1:8512). Choose **Sample salaries → salary → Mean → Offline replay** and select **Run analysis**. Expect three plotted pairs, a mean of **200**, one excluded salary, and the method reference `mean-01`.

The first index command downloads the encoder and builds the base index. The second adds the extended guidance and verifies it after reload. Later sessions only need the Streamlit command. If the app reports unavailable guidance, check the cached encoder and rebuild the extended index.

### Choose a model

| Mode | Behavior |
| --- | --- |
| **Offline replay** | Scripted model responses drive the real CrewAI flow. Retrieval, calculations, charts, validation, and export run locally. No Groq key is required. |
| **Live Groq** | Groq selects among supported options. The app sends issue counts, column aliases, method guidance, and aggregate statistics. Provider quotas apply. |

For live use, create a local `.env` from [the blank template](.env.example) if you do not already have one. Set `GROQ_API_KEY`. Optionally set `GROQ_MODEL` to a Groq model ID without the `groq/` provider prefix. Restart Streamlit and select **Live Groq**. Use synthetic data for demos.

## What gets checked

| Stage | Agent decision | Local checks |
| --- | --- | --- |
| Profiling | Prioritize a missing-value or duplicate issue | Pandas calculates counts and excludes identifier columns by name. |
| Visualization | Select a histogram or scatter plot | Validate the axes and plot only complete, finite observations. |
| Statistics | Select the requested mean or one-sample t-test using retrieved guidance | Check eligibility and compute the statistic with NumPy or SciPy. |
| Reporting | Order findings and choose plain or technical wording | Recalculate findings, verify citations, and compare the report with the active run before enabling download. |

### Scope and limits

- The app accepts a UTF-8 CSV up to 5 MB, 50,000 data rows, and 100 columns. Each run analyzes one numeric measurement.
- A missing reference is explained in the report. A contradictory citation or a result from another run blocks the report.
- The t-test requires at least two finite values and nonzero variance. The user must assess independence and whether the distributional assumptions are appropriate.
- This is a local, session-scoped demo. It has no account authentication. Changing an input invalidates the active download, but previously saved files remain on disk.

## Run the tests

After building the index, run these commands from the repository root.

```powershell
uv pip check --python .venv/Scripts/python.exe
$env:RUN_MINILM_TESTS = "1"
.\.venv\Scripts\python.exe -m pytest -q tests
```

The suite uses synthetic inputs and scripted model responses. The flag enables checks with the cached MiniLM encoder. Live Groq and browser checks are separate.

## Project guide

- [Architecture and data boundaries](ARCHITECTURE.md)
- [Two-presenter demo and expected results](docs/DEMO.md)
- [Development plan and feature ownership](docs/ROADMAP.md)

Built by **Deep** and **Maitri**. Node.js and Deep DevKit support the development workflow only.
