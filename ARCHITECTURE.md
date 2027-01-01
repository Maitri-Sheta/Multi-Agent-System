# AI Insight Agent architecture

[Run the application](README.md#run-locally) · [Demo script](docs/DEMO.md) · [Feature ownership](docs/ROADMAP.md)

One Streamlit process hosts the local demo. Each click on **Run analysis** creates a new [CrewAI Flow](orchestration.py). The app passes completion signals between stages and keeps the frame and intermediate results on the individual flow instance.

## Execution order

```mermaid
flowchart TD
    CSV["CSV and settings"] --> UI["Streamlit session"]
    UI --> P["1. Profile rows and prioritize an issue"]
    P --> C["2. Select and validate chart axes"]
    C --> S["3. Select a method and compute a finding"]
    N["Curated notes"] --> E["MiniLM note vectors"]
    E --> I["FAISS search"]
    Q["Method question"] --> M["MiniLM query vector"]
    M --> I
    I -->|Eligible note or reason| S
    S --> R["4. Plan and render the report"]
    R --> V{"Does the evidence match the active run?"}
    UI -->|Current upload and settings| V
    V -->|Yes| D["Verified findings, chart and Markdown"]
    V -->|No| X["Block display and download"]
```

| Stage | Code | Decision and validation |
| --- | --- | --- |
| Input | [orchestration_ui.py](orchestration_ui.py), [orchestration.py](orchestration.py) | Validate encoding, dimensions and header uniqueness. Check the selected measurement and optional benchmark before invoking a model. |
| Profile | [profiling](profiling/__init__.py), [agent](profiling/agent.py) | Compute missing counts, duplicates and eligible columns. The quality agent can choose an existing issue ID after consulting its evidence tool. Clean data needs no model recommendation. |
| Chart | [visualization.py](visualization.py) | Restrict chart choices to a histogram or scatter plot. Convert aliases back to real columns locally. In the integrated app, defer rendering until verification. A failed selection can leave the statistics stage usable. |
| Retrieval | [knowledge_index](knowledge_index/__init__.py), [extension](knowledge_extension.py), [retrieval.py](retrieval.py) | Embed curated notes with `all-MiniLM-L6-v2`. Search normalized vectors by inner product. Filter the top five matches by method, source ID and a minimum similarity of 0.35. |
| Statistics | [statistical_agent.py](statistical_agent.py) | Validate the method and measurement. Compute a mean or a two-sided one-sample t-test. Preserve the sample size, source IDs and any skip reason. |
| Report | [reporting](reporting/__init__.py), [editor](reporting/agent.py) | The editor proposes an order and wording style. Python builds the claims from validated findings. A rejected plan falls back to local ordering. |
| Results | [run_binding.py](run_binding.py), [results.py](results.py), [dashboard](results_ui.py) | Validate the active run, recompute findings and reconstruct the permitted report. Render the verified chart and make the checked Markdown bytes available for download. |

## Modes and data boundaries

- [Offline replay](demo_model.py) supplies deterministic model replies. Live Groq receives issue summaries, aliases, statistical guidance and aggregate values. The application keeps original headers and raw rows local.
- The index snapshot under `outputs/knowledge/` contains curated method notes and their vectors. The method question uses neither raw uploaded rows nor the user's benchmark.
- The session stores a fingerprint of the uploaded bytes, analysis settings and expected run ID. A second fingerprint binds the run ID to ordered frame values, schema, profile, statistical results, report and chart choices. The [same-mean regression](tests/test_run_binding.py) checks that changing rows cannot silently substitute a different chart.
- Changing an input clears the active result and invalidates its deferred download. A file already saved by the user stays on their device. Fingerprints detect mixed runs within the application. A hosted deployment would also need authentication and access controls.

## Example handoffs

Use a synthetic CSV with columns `employee_id,years,salary` and rows
`1,1,100`, `2,2,200`, `3,3,300` and `4,4,`. The examples below abbreviate IDs and guidance for readability.

| Output | Example | Consumer |
| --- | --- | --- |
| Profile | `{"rows":4,"duplicates":0,"numeric":["years","salary"],"identifiers":["employee_id"],"missing":{"employee_id":0,"years":0,"salary":1}}` | F02, F04 |
| Chart choice | `{"kind":"scatter","x":"years","y":"salary"}` | F02 renderer, F10 |
| Retrieved guidance | `{"source_id":"mean-01","text":"Report the number of non-missing values."}` | F04, F03 |
| Verified finding | `{"id":"m1","column":"salary","metric":"mean","value":200,"n":3,"source_ids":["mean-01"]}` | F03, F10 |
| Report claim | `{"finding_id":"m1","text":"Mean salary was 200 across 3 recorded salaries."}` | F10 |

The renderer shows three complete points. A report using four salaries
or claiming a causal effect fails review. The report records reasons for skipped
statistics and missing guidance.
