"""F10 results view and standalone synthetic preview while F09 is pending."""

import pandas as pd
import streamlit as st

from knowledge_extension import INTERPRETATION
from knowledge_index import NOTES, split_notes
from profiling import profile_dataframe
from reporting import build_statistical_report
from results import prepare_results
from statistical_agent import analyze
from visualization import choose_chart


def _show_findings(findings):
    st.subheader("Verified findings", anchor=False)
    for start in range(0, len(findings), 2):
        pair = findings[start:start + 2]
        for card, finding in zip(st.columns(len(pair)), pair):
            with card.container(border=True):
                comparison = finding["metric"] == "two_sided_p_value"
                label = "Two-sided p-value" if comparison else "Mean"
                st.metric(label, f"{finding['value']:.6g}")
                # Keep uploaded column names out of Markdown.
                st.text(finding["column"])
                n = finding["n"]
                sample = "1 observation" if n == 1 else f"{n} observations"
                if comparison:
                    sample += f" · Benchmark {finding['benchmark']:g}"
                st.caption(sample)
                sources = ", ".join(finding["source_ids"]) or "No citation"
                st.text(f"{finding['id']} · {sources}")


def _show_charts(figures):
    st.subheader("Charts", anchor=False)
    for figure in figures:
        with st.container(border=True):
            ax = figure.axes[0]
            if ax.collections:
                count = len(ax.collections[0].get_offsets())
                st.text(f"{ax.get_ylabel()} by {ax.get_xlabel()}")
                st.caption(f"Scatter plot · {count} complete pairs")
            else:
                st.text(f"Distribution of {ax.get_xlabel()}")
            st.pyplot(figure, width="stretch")


def _show_report(markdown):
    st.subheader("Report preview", anchor=False)
    with st.container(border=True, key="f10_report"):
        st.markdown(markdown)
        with st.expander("View Markdown source"):
            st.code(markdown, language="markdown", wrap_lines=True)


def show_results(frame, profile, results, report, chart_choices=()):
    """Render only the current run, after all evidence and download checks pass."""
    try:
        output = prepare_results(frame, profile, results, report, chart_choices)
    except ValueError:
        st.error("Verification failed. The report and download are blocked.", icon=":material/block:")
        st.write("Check the claims, observation counts and chart columns against the current data, "
                 "then generate the report again.")
        return

    findings = output["findings"]
    skipped = len(results) - len(findings)
    if output["warnings"]:
        st.warning("The AI draft failed review. The report uses verified statistics instead.")
    if skipped:
        st.info(f"Skipped analyses · {skipped}. See the report for the reason.")
    if findings:
        _show_findings(findings)
    else:
        st.info("No verified findings are available for this run.")

    with st.container(horizontal=True, vertical_alignment="center"):
        st.download_button("Download Markdown", output["download"], file_name="insights.md",
                           mime="text/markdown", on_click="ignore", type="primary",
                           icon=":material/download:")
        st.caption("insights.md · Text report only · Charts stay on this page")

    markdown = output["download"].decode("utf-8")
    if output["figures"]:
        charts, preview_column = st.columns(2, gap="medium")
        with charts:
            _show_charts(output["figures"])
        with preview_column:
            _show_report(markdown)
    else:
        _show_report(markdown)


def preview():
    st.set_page_config(page_title="Results review · AI Insight Agent", layout="wide")
    st.html("""<style>
        .stMainBlockContainer {max-width: 1120px; padding-block: 4rem;}
        .st-key-f10_sample {border-top: 4px solid #148477;}
        .st-key-f10_report h1, .st-key-f10_report h2 {font-size: 1.15rem;}
        @media (max-width: 760px) {
            .stMainBlockContainer {padding-inline: 1rem;}
        }
    </style>""")
    st.caption("AI INSIGHT AGENT  /  SYNTHETIC PREVIEW")
    st.title("Results review", anchor=False)
    st.write("Compare the salary findings with the chart and check what goes into the report.")
    with st.container(border=True, key="f10_sample"):
        scenario = st.radio("Review scenario", [
            "Verified report", "Wrong claim", "Wrong download", "Skipped comparison",
        ], horizontal=True)
        skipped = scenario == "Skipped comparison"
        salaries = [200, 200, 200, None] if skipped else [100, 200, 300, None]
        st.write("**Salaries**  " + " · ".join("Missing" if v is None else str(v) for v in salaries))
        st.caption("Benchmark 100 · Fixed model responses and curated notes · No Groq calls")
    frame = pd.DataFrame({"employee_id": [1, 2, 3, 4], "years": [1, 2, 3, 4], "salary": salaries})
    with st.spinner("Calculating and checking results…"):
        profile = profile_dataframe(frame)
        notes = split_notes(NOTES.read_text(encoding="utf-8") + "\n\n" + INTERPRETATION)
        sources = {note["source_id"]: note for note in notes}
        mean = analyze(frame, profile, lambda _: '{"column":"salary","method":"mean"}',
                       finding_id="m1", search=lambda _: [sources["mean-01"]])
        test = analyze(frame, profile, lambda _: '{"column":"salary","method":"ttest_1samp"}',
                       finding_id="t1", benchmark=100, benchmark_column="salary",
                       search=lambda _: [sources["interpretation-02"]])
        results = [mean, test]
        report = build_statistical_report(results, profile=profile)
        chart = choose_chart(profile, lambda _: '{"kind":"scatter","x":"years","y":"salary"}')

    if scenario == "Wrong claim":
        st.warning("The sample claim says 999. The calculated mean is 200.")
        report["claims"][0]["text"] = "Mean salary was 999 across 3 observations."
    elif scenario == "Wrong download":
        st.warning("The sample Markdown counts 4 salaries. Only 3 were recorded.")
        report["markdown"] = report["markdown"].replace("3 observations", "4 observations", 1)
    elif skipped:
        st.caption("All recorded salaries are equal. A one-sample t-test needs variation.")
    show_results(frame, profile, results, report, [chart])


if __name__ == "__main__":
    preview()
