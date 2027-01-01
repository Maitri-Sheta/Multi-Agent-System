"""F04 Streamlit panel with a standalone synthetic example."""

import json

import pandas as pd
import streamlit as st

from profiling import profile_dataframe
from statistical_agent import analyze, make_finding_id


def show_statistics(frame, profile, *, run_id, ask=None, guidance=None):
    st.subheader("Analyze a measurement")
    st.caption("Choose a numeric column to calculate its mean or compare it with a benchmark. Identifier columns are excluded.")
    columns = [name for name in profile.get("numeric", [])
               if name in frame and name not in profile.get("identifiers", [])]
    if not columns:
        st.info("No numeric measurements available.")
        return
    prefix = f"f04-{run_id}"
    column = st.selectbox("Measurement", columns, key=f"{prefix}-column")
    count = int(frame[column].count())
    st.caption(f"{count:,} of {len(frame):,} values recorded. Missing values are excluded.")
    mode = st.radio("Analysis", ["Mean", "One-sample t-test"], horizontal=True, key=f"{prefix}-mode")
    compare = mode == "One-sample t-test"
    options = {}
    if compare:
        st.caption("Use independent observations. For small samples, assume an approximately normal population.")
        benchmark = st.number_input("Benchmark", value=100.0, key=f"{prefix}-{column}-benchmark",
                                    help="Enter the reference mean in the same units as the measurement.")
        options = {"benchmark": benchmark, "benchmark_column": column}

    if ask is None:
        st.caption("Manual method selection. Calculations run locally without Groq.")

        def ask(prompt):
            return json.dumps({"method": "ttest_1samp" if compare else "mean", "column": column})

    if not st.button("Run analysis", type="primary", width="stretch", key=f"{prefix}-run"):
        return
    with st.spinner("Calculating..."):
        result = analyze(frame, {**profile, "numeric": [column]}, ask,
                         finding_id=make_finding_id(run_id, column, options.get("benchmark")),
                         guidance=guidance, **options)
    finding = result["finding"]
    if finding is None:
        st.warning(result["skip_reason"])
        if compare and count == 1:
            st.info("Choose Mean to show the single recorded value, or select a measurement with more observations.")
        return
    with st.container(border=True):
        st.subheader("Result")
        st.text(f"Measurement: {column}")
        st.metric("Two-sided p-value" if compare else "Mean", f"{finding['value']:.6g}")
        st.write(f"Observations used: {finding['n']} of {len(frame)}")
        if compare:
            st.write(f"Benchmark: {result['benchmark']:g} | t statistic: {result['statistic']:.6g}")
            st.caption("The p-value measures how unusual a result this extreme would be if the population mean equaled the benchmark.")
        if result["guidance_reason"]:
            st.caption(result["guidance_reason"])


if __name__ == "__main__":
    st.set_page_config(page_title="Statistics explorer", layout="centered")
    st.title("Statistics explorer")
    st.caption("Synthetic employee data · Local calculations")
    single = st.checkbox("Keep only one recorded salary")
    sample = pd.DataFrame({"employee_id": [1, 2, 3, 4], "years": [1, 2, 3, 4],
                           "salary": [100, None, None, None] if single else [100, 200, 300, None]})
    sample_profile = profile_dataframe(sample)
    st.dataframe(sample, hide_index=True, width="stretch")
    st.caption(f"F01 profile · {sample_profile['rows']} rows · "
               f"Missing salaries: {sample_profile['missing']['salary']}")
    st.divider()
    show_statistics(sample, sample_profile, run_id=f"sample-{single}")
