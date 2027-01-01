# AI Insight Agent design

This is the working agreement for the [two-developer roadmap](docs/ROADMAP.md).
The analytics application is still in planning. Run a single Streamlit process
for the local demo. Node.js and Deep DevKit support development only.

## Data flow

1. Streamlit validates a CSV and assigns a separate run to each upload.
   Keep the frame, results and generated files scoped to the current session and run.
2. CrewAI coordinates four agents. Pandas tools compute the profile (F01).
   The visualization agent (F02) and statistical agent (F04) can both use it.
3. Sentence-Transformers and FAISS retrieve curated method notes (F05–F08).
   The statistical agent recommends a method. Python checks prerequisites and
   computes results. The visualization agent selects an allowed chart, and
   Matplotlib or Seaborn renders it from the current run's frame.
4. The report agent (F03) interprets verified results. Streamlit displays
   the evidence, charts and Markdown download (F09–F10).

## Shared examples for independent development

Use a synthetic CSV with columns `employee_id,years,salary` and rows
`1,1,100`, `2,2,200`, `3,3,300` and `4,4,`. Both laptops can use these
examples before upstream modules are ready.

| Output | Example | Consumer |
| --- | --- | --- |
| Profile | `{"rows":4,"duplicates":0,"numeric":["years","salary"],"identifiers":["employee_id"],"missing":{"employee_id":0,"years":0,"salary":1}}` | F02, F04 |
| Chart choice | `{"kind":"scatter","x":"years","y":"salary"}` | F02 renderer, F10 |
| Retrieved guidance | `{"source_id":"mean-01","text":"Report the number of non-missing values."}` | F04, F03 |
| Verified finding | `{"id":"m1","column":"salary","metric":"mean","value":200,"n":3,"source_ids":["mean-01"]}` | F03, F10 |
| Report claim | `{"finding_id":"m1","text":"Mean salary was 200 across 3 recorded salaries."}` | F10 |

The renderer should show three complete points. A report using four salaries
or claiming a causal effect should fail review. Record a reason for skipped
statistics and missing guidance. Never invent a result or a reference.

## Data boundaries

- Keep Groq credentials local. Use only synthetic data in shared tests.
  Send only the permitted summaries required by a prompt. Keep raw rows local.
- Index general statistical guidance only. Do not put uploads, charts,
  individual findings or conversation memory in the shared index.
- Use stubbed model responses in automated tests. Check live Groq behavior
  separately before the demo. Verify that a second session cannot see the
  first session's data or downloads, including for identical upload names.
