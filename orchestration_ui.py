"""F09 Streamlit workspace. All upload artifacts belong to the active session."""

import streamlit as st

from orchestration import groq_model, parse_csv, run_csv
from demo_model import DemoModel
from profiling import profile_dataframe

SAMPLE = b"employee_id,years,salary\n1,1,100\n2,2,200\n3,3,300\n4,4,\n"
RESULT = "f09_result"


def workspace_header():
    # Only static content goes into HTML. Uploaded labels use native text widgets.
    st.html("""
    <style>
      .stMainBlockContainer {max-width: 1180px; padding-top: 4rem;}
      .f09-banner {
        background: linear-gradient(115deg,#0c2136,#103f48);
        color: #f4fbff; padding: 1.5rem 1.8rem; border-radius: 18px;
      }
      .f09-banner small {color:#8ee5cf; font-weight:700; letter-spacing:.14em;}
      .f09-banner h1 {color:inherit; font-size:clamp(1.65rem,4vw,2.35rem);
                      letter-spacing:-.035em; padding:.35rem 0 1.1rem; margin:0;}
      .f09-banner ol {display:grid; grid-template-columns:repeat(4,1fr);
                      padding:0; margin:0; gap:.7rem; list-style:none;}
      .f09-banner li {border-top:1px solid #62838c; padding:.65rem 0 0;
                      font-size:.95rem; margin:0;}
      .f09-banner b {color:#8ee5cf; font-variant-numeric:tabular-nums; margin-right:.45rem;}
      .st-key-f09_run button {background:#086357; color:white; border:1px solid #086357;
                               font-weight:650; min-height:2.9rem;}
      .st-key-f09_run button:hover {background:#06483f; border-color:#06483f;}
      .st-key-f09_run button:focus-visible {outline:3px solid #28a993; outline-offset:3px;}
      .st-key-f09_report h1 {font-size:1.2rem; padding-top:.2rem;}
      .st-key-f09_report {overflow-wrap:anywhere;}
      @media(max-width:760px) {
        .stMainBlockContainer {padding-inline:1rem;}
        .f09-banner {padding:1.15rem;}
        .f09-banner ol {grid-template-columns:repeat(2,1fr);}
      }
    </style>
    <header class="f09-banner">
      <small>AI INSIGHT AGENT &nbsp; / &nbsp; CREWAI</small>
      <h1>CSV analysis workspace</h1>
      <ol aria-label="Analysis stages">
        <li><b>01</b> Profile data</li><li><b>02</b> Choose a chart</li>
        <li><b>03</b> Calculate</li><li><b>04</b> Write report</li>
      </ol>
    </header>
    """)


def clear_result():
    st.session_state.pop(RESULT, None)


def change_input():
    clear_result()
    for key in ("f09_target", "f09_method", "f09_benchmark", "f09_mode"):
        st.session_state.pop(key, None)


def show_run(run, steps):
    st.divider()
    heading, clear = st.columns([3, 1], vertical_alignment="center")
    heading.subheader("Agent results", anchor=False)
    clear.button("Clear results", on_click=clear_result, width="stretch")
    st.caption(f"{'Offline replay' if steps is not None else 'Live Groq selected'} · Run {run['run_id']}")
    if steps is not None:
        with st.expander(f"Replay trace · {len(steps)} scripted model calls"):
            for number, step in enumerate(steps, 1):
                st.write(f"{number}. {step}")
            st.caption("Python can complete or skip a stage without a model call.")

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("01 · Profiling", anchor=False)
        profile = run["profile"]
        quality = run["quality"]
        st.caption("Pandas checks the records before the agent selects a review priority.")
        st.metric("Rows analyzed", f"{profile['rows']:,}")
        st.write(f"Duplicate rows: {profile['duplicates']:,} · Missing values: {sum(profile['missing'].values()):,}")
        item = quality["recommendation"]
        if item:
            if item["action"] == "review_missing":
                st.text(f"Review missing values in {item['column']} ({item['affected']} affected).")
            else:
                st.write(f"Review duplicate rows ({item['affected']} affected).")
        elif quality["status"] == "no_issues":
            st.success("No missing values or duplicate rows found.")
        else:
            st.warning("No validated model recommendation. The profile still uses the uploaded data.")
        with st.expander("Profile passed to the next stages"):
            st.caption(f"Review priority · {quality['status']}")
            st.json(profile)

    with right, st.container(border=True):
        st.subheader("02 · Visualization", anchor=False)
        if run["figure"] is None:
            st.warning(run["chart_reason"])
        else:
            st.caption("The agent selects the chart. Matplotlib plots complete observations.")
            st.pyplot(run["figure"], clear_figure=False)
            with st.expander("Validated chart selection"):
                st.json(run["chart"])

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("03 · Statistical analysis", anchor=False)
        result = run["results"][0]
        fact = result["finding"]
        if fact is None:
            st.warning(result["skip_reason"])
        else:
            st.caption("Python calculates the result using the selected method.")
            st.text(f"Measurement: {fact['column']} · {fact['n']} observations")
            is_mean = fact["metric"] == "mean"
            st.metric("Mean" if is_mean else "Two-sided p-value", f"{fact['value']:.6g}")
            if not is_mean:
                st.caption(f"Benchmark {fact['benchmark']:g} · t statistic {fact['statistic']:.6g}")
            if result.get("guidance"):
                note = result["guidance"]
                with st.expander(f"Retrieved guidance · {note['source_id']}"):
                    st.text(note["text"])
            elif result.get("guidance_reason"):
                st.warning(result["guidance_reason"])
            with st.expander("Verified finding passed to reporting"):
                st.json(fact)

    with right, st.container(border=True, key="f09_report"):
        st.subheader("04 · Reporting", anchor=False)
        report = run["report"]
        st.caption({"accepted": "Validated report plan", "fallback": "Fallback report",
                    "local": "Local report"}[report["status"]])
        if report["warnings"]:
            st.warning("Using the local report order because the model plan did not pass validation.")
        st.markdown(report["markdown"])


def choose_data():
    st.subheader("Dataset", anchor=False)
    source = st.radio("Data source", ["Sample salaries", "Upload CSV"], horizontal=True,
                      on_change=change_input)
    if source == "Sample salaries":
        data = SAMPLE
    else:
        upload = st.file_uploader("UTF-8 CSV · up to 5 MB, 50,000 rows and 100 columns",
                                  type=["csv"], max_upload_size=5, on_change=change_input)
        if upload is None:
            clear_result()
            return None
        data = upload.getvalue()
    try:
        frame = parse_csv(data)
        profile = profile_dataframe(frame)
    except ValueError as error:
        clear_result()
        st.error(str(error))
        return None
    st.caption(f"{len(frame):,} rows · {len(frame.columns)} columns · "
               f"{len(profile['numeric'])} numeric measurements")
    st.dataframe(frame.head(8), hide_index=True, width="stretch")
    if len(frame) > 8:
        st.caption("Showing the first 8 rows. Analysis uses the entire file.")
    if source == "Sample salaries":
        st.download_button("Download sample CSV", data, file_name="salaries.csv",
                           mime="text/csv", on_click="ignore")
    return data, profile


def main():
    st.set_page_config(page_title="CSV analysis | AI Insight Agent", layout="wide")
    workspace_header()
    preview, controls = st.columns([1.1, 1])
    with preview, st.container(border=True):
        dataset = choose_data()
    with controls, st.container(border=True):
        st.subheader("Analysis settings", anchor=False)
        if dataset is None:
            st.info("Choose a valid CSV to see its measurements and run the flow.")
            return
        data, profile = dataset
        columns = profile["numeric"]
        target, benchmark = None, None
        if columns:
            target = st.selectbox("Measurement", columns, index=columns.index("salary") if "salary" in columns else 0,
                                  key="f09_target", on_change=clear_result,
                                  help="Identifier columns are excluded. Missing measurements are skipped.")
            method = st.radio("Statistic", ["Mean", "One-sample t-test"], horizontal=True,
                              key="f09_method", on_change=clear_result)
            if method == "One-sample t-test":
                benchmark = st.number_input("Benchmark", value=100.0, key="f09_benchmark", on_change=clear_result)
                st.caption("Use independent observations. For small samples, assume approximate normality.")
        else:
            st.info("No numeric measurements. Run to see the profile and skipped analysis.")
        mode = st.radio("Model", ["Offline replay", "Live Groq"], horizontal=True,
                        key="f09_mode", on_change=clear_result)
        offline = mode == "Offline replay"
        if offline:
            st.caption("Scripted replies with real CrewAI, local search and Python calculations. No API calls.")
        else:
            st.warning("Use synthetic data. Running sends issue counts, aliases, method guidance and "
                       "aggregate statistics to Groq. API usage counts toward your quota.")
        run = st.button("Run analysis", type="primary", width="stretch", key="f09_run")
    if run:
        clear_result()
        with st.spinner("Running the CrewAI flow. The first local search can take a moment…"):
            try:
                model = DemoModel(profile, target, benchmark) if offline else groq_model()
                result = run_csv(data, llm=model, measurement=target, benchmark=benchmark)
            except Exception:
                st.error("Analysis could not finish. Check the CSV and local dependencies. "
                         "For live mode, check GROQ_API_KEY and GROQ_MODEL in .env.")
                return
            st.session_state[RESULT] = (result, list(model.steps) if offline else None)
    if RESULT in st.session_state:
        show_run(*st.session_state[RESULT])



if __name__ == "__main__":
    main()
