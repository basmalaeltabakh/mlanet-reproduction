"""mLANet reproduction: presentation app. Run from the repo root:  streamlit run ui/streamlit_app.py"""
import streamlit as st

st.set_page_config(layout="wide")

page = st.navigation(
    [
        st.Page("app_pages/overview.py", title="The paper", icon=":material/menu_book:", default=True,
                help="What the paper is, where it was published and how the venue is rated, and what we reproduced."),
        st.Page("app_pages/idea.py", title="The idea", icon=":material/lightbulb:",
                help="A plain-language walk through the mLANet model and how data flows through it."),
        st.Page("app_pages/results.py", title="Results vs paper", icon=":material/bar_chart:",
                help="Our test errors next to the paper's Table 3, with the gap for every dataset and horizon."),
        st.Page("app_pages/analysis.py", title="Analysis", icon=":material/analytics:",
                help="What we found: paper versus released code, the parameter-count puzzle, limits and what was not run."),
    ],
    position="top",
)
st.title(page.title, icon=page.icon)
page.run()
