"""F07 manual preview for synthetic retrieval and report checks."""

import json

import pandas as pd
import streamlit as st

from profiling import profile_dataframe
from reporting import build_statistical_report
from retrieval import METHOD_SOURCES, QUESTIONS
from statistical_agent import analyze
from statistical_ui import local_search


def unavailable(query):
    raise ConnectionError("Simulated index outage")


SCENARIOS = {
    "Local FAISS index": "Search the saved index with MiniLM. The first search may take a moment.",
    "No matches": "Simulate a successful search that returns no relevant notes.",
    "Search unavailable": "Simulate an offline index and check that calculations still appear.",
    "Mismatched citation": "Replace the mean citation with a fictional ID to test report validation.",
}


def show_evidence(title, method, expected, result):
    st.subheader(title, anchor=False)
    finding = result["finding"]
    if finding is None:
        st.warning(result["skip_reason"])
        return
    label = "Mean salary" if method == "mean" else "Two-sided p-value"
    st.metric(label, f"{finding['value']:.6g}")
    st.caption(f"{finding['n']} observations · Finding {finding['id']}")
    note = result.get("guidance")
    source = note["source_id"] if note else None
    st.markdown("**Expected**  " + " or ".join(f"`{item}`" for item in expected))
    st.markdown(f"**Retrieved**  `{source}`" if source else "**Retrieved**  None")
    cited = finding["source_ids"]
    st.markdown(f"**Cited by finding**  `{cited[0]}`" if cited else "**Cited by finding**  None")
    if not note:
        st.warning(result["guidance_reason"])
    elif source not in expected:
        st.error("Unexpected source")
    elif cited != [source]:
        st.error("Citation differs from the retrieved source.")
    else:
        st.success("Source and citation match.")
    with st.expander("Search evidence"):
        st.caption("Method question")
        st.write(QUESTIONS[method])
        if note:
            st.caption("Retrieved guidance")
            st.text(note["text"])


def preview():
    st.set_page_config(page_title="Retrieval review", layout="wide")
    st.html("""<style>
        .stMainBlockContainer {max-width: 1080px; padding-top: 4rem;}
        .st-key-scenario {border-top: 4px solid #13897e; border-radius: 1rem;}
        .st-key-report h1 {font-size: 1.35rem;}
        @media (max-width: 800px) {
            .stMainBlockContainer {padding-inline: 1rem;}
        }
    </style>""")
    st.caption("AI INSIGHT AGENT   /   F07   ·   LOCAL REVIEW")
    st.title("Retrieval review", anchor=False)
    st.write("Trace each method from the search question to the citation in the report.")
    with st.container(border=True, key="scenario"):
        mode = st.radio("Search scenario", list(SCENARIOS), horizontal=True)
        st.caption(SCENARIOS[mode])
        st.divider()
        sample, action = st.columns([3, 1], vertical_alignment="center")
        sample.markdown("**Synthetic salaries** &nbsp; 100 · 200 · 300 · missing")
        sample.caption("Benchmark 100 · No Groq calls · Simulations leave the index unchanged")
        run = action.button("Run review", type="primary", width="stretch")
    if not run:
        st.info("Run the review to check the mean and one-sample t-test against their expected sources.")
        return

    frame = pd.DataFrame({"salary": [100, 200, 300, None]})
    profile = profile_dataframe(frame)
    results = []
    cases = [
        ("Mean", "mean", "m1", sorted(METHOD_SOURCES[QUESTIONS["mean"]]), {}),
        ("One-sample t-test", "ttest_1samp", "t1", sorted(METHOD_SOURCES[QUESTIONS["ttest_1samp"]]),
         {"benchmark": 100, "benchmark_column": "salary"}),
    ]
    with st.spinner("Checking both methods and their citations…"):
        for _, method, key, expected, options in cases:
            search = local_search
            if mode == "No matches":
                search = lambda query: []
            elif mode == "Search unavailable":
                search = unavailable
            elif mode == "Mismatched citation":
                search = lambda query, source=expected[0]: [
                    {"source_id": source, "text": "Synthetic guidance for citation validation."}
                ]
            answer = json.dumps({"method": method, "column": "salary"})
            result = analyze(frame, profile, lambda prompt: answer, finding_id=key,
                             search=search, **options)
            if mode == "Mismatched citation" and key == "m1" and result["finding"]:
                result["finding"]["source_ids"] = ["invented"]
            results.append(result)
    sources = [r["guidance"]["source_id"] if r.get("guidance") else None for r in results]
    hits = sum(source in case[3] for source, case in zip(sources, cases))
    st.subheader("Source checks", anchor=False)
    kind = "Local FAISS" if mode == "Local FAISS index" else "Simulation"
    st.caption(f"{kind} · {hits} of {len(cases)} expected sources retrieved · Citation checks shown separately")
    for panel, case, result in zip(st.columns(2), cases, results):
        title, method, _, expected, _ = case
        with panel, st.container(border=True):
            show_evidence(title, method, expected, result)

    st.subheader("Report preview", anchor=False)
    if any(source and source not in case[3] for source, case in zip(sources, cases)):
        st.error("Report blocked. A retrieved source does not match the requested method.")
        return
    try:
        report = build_statistical_report(results, profile=profile)
    except ValueError as error:
        st.error(f"Report blocked. {error}")
        return
    with st.container(border=True, key="report"):
        st.markdown(report["markdown"])
        with st.expander("Raw Markdown"):
            st.code(report["markdown"], language="markdown", wrap_lines=True)


if __name__ == "__main__":
    preview()
