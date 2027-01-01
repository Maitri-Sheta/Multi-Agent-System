# AI Insight Agent • 24-hour team plan

All eleven features were verified on [d19aa01](https://github.com/Maitri-Sheta/Multi-Agent-System/commit/d19aa01cddc9428108694bbc0dbccc8eb538f345).
The table below preserves the original work split. See the [quickstart](../README.md)
to run the application or the [joint demo](DEMO.md) to present it.

## Original plan

The goal is a local demo that takes a CSV through profiling, statistical
analysis, chart selection and a downloadable Markdown report. Use synthetic
data for the demo. See [the shared interfaces](../ARCHITECTURE.md).

## Two laptops, two personal branches

**A** is Deep. **B** is the second developer. Each works on their own named
branch in a separate clone. Keep the same branch when rotating responsibilities.
Five implementation iterations lead into the joint verification.

Keep the DevKit configuration and its skill lock together. Both developers
start from the same commit and keep separate local checkpoints.

### Optional developer tooling

Use Node.js 22.13 or newer and npm. From the project root on your own branch run

```sh
npm ci --ignore-scripts
npm run devkit:setup
```

This restores missing local checklists and verifies the pinned setup. In Codex,
use `STATUS` to inspect progress or `RESUME` after a break. Run
`npm run devkit:check` to verify toolkit integrity separately from app tests.

Each clone owns its root PROJECT_STATUS.md, FEATURES.md and DEVELOPMENT_LOG.md.
Git ignores these files. Switching branches in one clone keeps the same local
checkpoints. Record shared evidence in the pull request and keep this roadmap
stable during each iteration.

## Feature assignments

All hours are relative to kickoff. In hour 0–1 agree on the example inputs and
expected outputs, then check each laptop's Groq access with synthetic data.
Use the interface examples to work independently until integration.

| Hours | ID | Owner | Deliverable | Acceptance check |
| --- | --- | --- | --- | --- |
| 1–4 | F01 | A | Profile agent and Pandas tools | Count nulls and duplicates correctly and exclude ID fields from measurements. |
| 1–4 | F02 | B | Visualization agent and plotting tools | Render a valid chart from the sample profile and reject unknown columns. |
| 5–8 | F03 | A | Insight agent and Markdown export | Trace each number to a computed finding and flag unsupported causal claims. |
| 5–8 | F04 | B | Statistical agent and SciPy tools | Run a supported comparison and skip an invalid one with a reason. |
| 9–10.5 | F05 | A | Knowledge chunks, embeddings and FAISS index | Retrieve an indexed reference by its stable ID after reload. |
| 9–10.5 | F06 | B | Retrieval and prompt context | A relevant reference reaches the statistical prompt. An empty search returns no invented citation. |
| 10.5–12 | F07 | A | Test retrieval and connect it to reporting | Use a known query to verify source IDs and fallback behavior. |
| 10.5–12 | F08 | B | Extend and test the knowledge index | Add an interpretation rule and verify its source survives reindexing. |
| 19–22 | F09 | A | CrewAI orchestration and Streamlit upload | Run the four agents and keep each session's input and artifacts separate. |
| 19–22 | F10 | B | Results, report download and AI evaluation | Display verified findings and charts, download Markdown and detect an injected wrong number. |
| 22–24 | F11 | Both | Final demonstration | Check a fresh setup, valid and invalid CSVs, two sessions and one live Groq run. Record any untested behavior. |

## Integration at hours 4–5, 8–9, 12–13 and 22–24

1. Both developers run their feature tests and push only their named branches.
2. The lead merges the teammate's branch into their own, resolves conflicts,
   then runs the combined tests. Keep the lead's branch as the integration branch.
3. The lead pushes the combined revision and opens a pull request to `main`.
   Record both feature IDs, the commit ID, tests run, outcomes and known gaps.
4. The teammate verifies that exact revision independently. Retest after fixes.
   Merge with a merge commit only when both developers approve the combined result.
5. Both developers fast-forward their personal branches to the merged `main`
   before starting the next iteration. If histories diverge, review the extra
   work together. Never overwrite the other developer's commits.

Reserve hours 13–19 for rest and contingency. Keep generated reports,
private data, credentials and local checkpoints out of shared commits.
