"""F08 standalone preview of an isolated knowledge index rebuild."""

import streamlit as st


def _reset_checks():
    for key in ("f08_matches", "f08_baseline", "f08_builds"):
        st.session_state.pop(key, None)


def show_knowledge_check():
    st.title("Knowledge index check")
    st.write("Check which statistical note ranks first for each question, then rebuild to verify the interpretation rule.")
    st.caption("Runs locally with MiniLM and FAISS. Temporary builds leave your saved index unchanged.")
    try:
        from knowledge_extension import CHECKS, evaluate_rebuild
    except ImportError:
        st.error("The F05 knowledge package and its dependencies are required for this check.")
        return

    st.subheader("Choose a question")
    expected = st.selectbox("Test question", list(CHECKS), format_func=CHECKS.get)
    st.caption("Each build checks all three questions. Switch questions to inspect the latest results without rebuilding.")
    if st.button("Build and verify", type="primary", width="stretch"):
        st.session_state.pop("f08_matches", None)
        with st.spinner("Embedding notes and checking the reloaded index…"):
            try:
                matches = evaluate_rebuild()
            except (OSError, ValueError, RuntimeError, ImportError):
                st.error("The check could not finish. Verify the cached MiniLM model and curated notes, then retry.")
                return
        st.session_state.f08_matches = matches
        st.session_state.f08_builds = st.session_state.get("f08_builds", 0) + 1
        current = matches["interpretation-02"]
        if current["source_id"] == "interpretation-02":
            st.session_state.setdefault("f08_baseline", (st.session_state.f08_builds, current["text"]))

    matches = st.session_state.get("f08_matches")
    if not matches:
        return

    count = st.session_state.f08_builds
    correct = sum(source == match["source_id"] for source, match in matches.items())
    st.subheader(f"Build {count} · {correct} of {len(CHECKS)} sources matched")
    if correct != len(CHECKS):
        st.warning("Some questions returned unexpected sources. Open the source summary to review them.")

    match = matches[expected]
    with st.container(border=True):
        st.subheader("Top match", anchor=False)
        st.write(CHECKS[expected])
        if match["source_id"] != expected:
            st.warning(f"Expected {expected}. Review the returned note before using it.")
        st.text(f"Source: {match['source_id']}")
        st.metric("Cosine similarity", f"{match['score']:.4f}")
        st.caption("Higher scores indicate closer matches in meaning. The score is not a probability.")
        st.text(match["text"])

    st.subheader("Interpretation rule")
    current = matches["interpretation-02"]
    baseline = st.session_state.get("f08_baseline")
    if current["source_id"] != "interpretation-02":
        st.warning("The interpretation question did not return interpretation-02. Preservation could not be verified.")
    elif count == baseline[0]:
        st.info("Reference recorded for interpretation-02. Select Build and verify again to compare the source ID and text.")
    elif current["text"] != baseline[1]:
        st.warning(f"The text for interpretation-02 changed since build {baseline[0]}.")
    else:
        st.success(f"Source interpretation-02 and its text match build {baseline[0]}.")

    with st.expander("Source summary"):
        for source, result in matches.items():
            st.write(CHECKS[source])
            st.caption(f"Expected {source} · Returned {result['source_id']} · Similarity {result['score']:.4f}")
    st.button("Reset comparison", on_click=_reset_checks, help="Clear the results and reference for this session only.")


if __name__ == "__main__":
    st.set_page_config(page_title="Knowledge index check", layout="centered")
    show_knowledge_check()
