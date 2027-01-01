"""F02 chart panel and standalone synthetic preview for manual testing."""

import pandas as pd
import streamlit as st

from visualization import _measurements, choose_chart, prepare_chart, render_chart


def show_visualization(frame, profile, *, run_id, ask=None):
    """F09 can pass the current upload's run ID and model callback."""
    st.subheader("Explore measurements")
    st.caption("Choose numeric measurements to compare. Identifier columns are excluded.")
    try:
        columns = _measurements(profile)
    except ValueError as error:
        st.info(str(error))
        return

    prefix = f"f02-{run_id}"
    options = ["Scatter plot", "Histogram"] if len(columns) > 1 else ["Histogram"]
    if ask is not None:
        options.append("Let AI choose")
    mode = st.radio("Chart type", options, horizontal=True, key=f"{prefix}-mode")
    choice = None
    if mode == "Let AI choose":
        if st.button("Recommend chart", key=f"{prefix}-recommend"):
            st.session_state.pop(prefix, None)
            with st.spinner("Choosing a chart…"):
                try:
                    st.session_state[prefix] = choose_chart(profile, ask)
                except Exception:
                    st.error("No valid recommendation received. Retry or choose a chart manually.")
                    return
        choice = st.session_state.get(prefix)
        if choice is None:
            return
    else:
        if mode == "Scatter plot":
            left, right = st.columns(2)
            x = left.selectbox("X-axis", columns, key=f"{prefix}-x")
            y = right.selectbox("Y-axis", [name for name in columns if name != x],
                             key=f"{prefix}-y-{x}")
            choice = {"kind": "scatter", "x": x, "y": y}
        else:
            x = st.selectbox("X-axis", columns, key=f"{prefix}-hist-x")
            choice = {"kind": "histogram", "x": x}

    try:
        figure = render_chart(frame, profile, choice)
        plotted = prepare_chart(frame, profile, choice)
    except ValueError as error:
        st.warning(str(error))
        return
    scatter = choice["kind"] == "scatter"
    title = "Scatter plot" if scatter else "Histogram"
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.text(" vs ".join(reversed(plotted.columns)) if scatter else plotted.columns[0])
        st.caption(f"{len(plotted):,} of {len(frame):,} rows plotted")
        if len(plotted) < len(frame):
            st.caption("Rows with missing or infinite values on the selected axes were excluded.")
        ax = figure.axes[0]
        ax.set_axisbelow(True)
        ax.grid(axis="both" if scatter else "y", color="#DFE6EC", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        for mark in [*ax.collections, *ax.patches]:
            mark.set_facecolor("#08756E")
            mark.set_edgecolor("white")
        if scatter:
            ax.collections[0].set_sizes([72])
        st.pyplot(figure, width="stretch", clear_figure=True)
        with st.expander("View plotted values"):
            st.dataframe(plotted, hide_index=True, width="stretch")


if __name__ == "__main__":
    st.set_page_config(page_title="Chart explorer", layout="centered")
    st.title("Chart explorer")
    st.caption("Synthetic employee data | Manual selection")
    sample = pd.DataFrame({"employee_id": [1, 2, 3, 4], "years": [1, 2, 3, 4],
                           "salary": [100, 200, 300, None]})
    sample_profile = {"rows": 4, "duplicates": 0, "numeric": ["years", "salary"],
                      "identifiers": ["employee_id"],
                      "missing": {"employee_id": 0, "years": 0, "salary": 1}}
    with st.expander("View all four sample rows"):
        st.dataframe(sample, hide_index=True, width="stretch")
    show_visualization(sample, sample_profile, run_id="sample")
