import pandas as pd
import streamlit as st

from lib import comparison, load_runs

runs = load_runs()

st.caption("An independent PyTorch reproduction, with an honest comparison against the published numbers.")

with st.container(border=True):
    st.subheader("mLANet: an efficient recurrent neural network for long-term time series forecasting")
    st.write("Jihua Jiang, Bin Jiang, Yong Wang, Duoqian Miao")
    c = st.container(horizontal=True)
    c.badge("Knowledge-Based Systems, vol. 325", icon=":material/article:")
    c.badge("Published online 2025-09-05", icon=":material/event:")
    c.badge("Article 113971", icon=":material/tag:")
    st.markdown(
        "[Paper (DOI)](https://doi.org/10.1016/j.knosys.2025.113971) · "
        "[Authors' code](https://github.com/jiangjihua8/mLANet)"
    )

left, right = st.columns(2, gap="large")

with left:
    st.subheader("What the paper is about")
    st.markdown(
        "**Task.** Long-term forecasting of multivariate time series: look at the last 720 time steps of every "
        "variable and predict the next 96, 192, 336 or 720.\n\n"
        "**The argument.** Transformers struggle to model causality and gradual evolution in time series, and classic "
        "RNNs struggle with long-range dependencies. The authors build a recurrent model around the **mLSTM** "
        "(the matrix-memory cell of xLSTM) plus a convolution-and-attention module they call **AECCM**.\n\n"
        "**The claim.** State-of-the-art accuracy on seven public datasets (ETTh1, ETTh2, ETTm1, ETTm2, Weather, "
        "Electricity, Traffic) with a small model (about 1.6 million parameters)."
    )

with right:
    st.subheader("Where the material came from")
    st.markdown(
        "- **Paper:** Elsevier, *Knowledge-Based Systems* 325 (2025) 113971.\n"
        "- **Authors' released code:** read as a specification wherever the paper and the code disagree. "
        "Our implementation is written independently, not copied.\n"
        "- **xLSTM** (Beck et al., 2024): the mLSTM equations were derived from this paper.\n"
        "- **PRformer** (the baseline whose embedding mLANet reuses): read for the embedding design.\n"
        "- **Datasets:** ETT from the original ETDataset repository (CC BY-ND 4.0); Weather, Electricity and "
        "Traffic from the standard benchmark archive."
    )

st.subheader("How the venue is rated")
venue = pd.DataFrame(
    [
        {"Indicator": "Quartile (best category)", "Value": "Q1",
         "Source": "consistent across the aggregators we checked (e.g. researcher.life)"},
        {"Indicator": "CiteScore (Scopus, 2025 rating)", "Value": "13.7",
         "Source": "TU Dresden research portal; other aggregators list about 12"},
        {"Indicator": "SJR", "Value": "1.75 to 1.93",
         "Source": "differs by aggregator and year"},
        {"Indicator": "Impact factor (Clarivate JCR)", "Value": "not verified",
         "Source": "the only figure found was for 2020 (8.0); check JCR for the current value"},
        {"Indicator": "Publication year", "Value": "2025", "Source": "the paper itself"},
    ]
)
st.dataframe(venue, hide_index=True, width="stretch",
             alt="Venue indicators for Knowledge-Based Systems: Q1, CiteScore about 13.7, impact factor not verified")
st.caption(
    "Metrics come from third-party aggregators and vary by source and year, so treat them as indicative. "
    "Cite Scopus, SCImago or Clarivate directly in a formal report."
)

st.subheader("What we reproduced")
if runs.empty:
    st.error("No run results found in `runs/`.")
else:
    cmp_ = comparison(runs, "3-seed mean")
    prim = runs[runs["evidence"] == "primary_reproduction"]
    m = st.container(horizontal=True)
    m.metric("Datasets run", prim["dataset"].nunique(), help="ETTh1, ETTh2, ETTm1, ETTm2")
    m.metric("Training runs", len(prim), border=True)
    m.metric("Configurations within ±0.005 of the paper", f"{int(cmp_['within'].sum())} of {len(cmp_)}", border=True,
             help="Both MSE and MAE must be within 0.005. ETTh1 uses its 3-seed mean.")
    m.metric("Mean |gap| in MSE", f"{cmp_['d_mse'].abs().mean():.4f}", border=True)
    cnt = cmp_.assign(inside=cmp_["within"].astype(int), outside=(~cmp_["within"]).astype(int)).groupby("dataset")[["inside", "outside"]].sum().reset_index()
    cnt.columns = ["dataset", "Within ±0.005", "Outside ±0.005"]
    st.echarts_chart(
        {"legend": {}, "tooltip": {"trigger": "axis"}, "dataset": {"source": cnt},
         "xAxis": {"type": "category"}, "yAxis": {"name": "horizons (of 4)", "max": 4, "interval": 1},
         "series": [{"type": "bar", "stack": "n", "encode": {"x": "dataset", "y": "Within ±0.005"}},
                    {"type": "bar", "stack": "n", "encode": {"x": "dataset", "y": "Outside ±0.005"}}]},
        height=280,
        alt="For each ETT dataset, how many of the four horizons are within 0.005 of the paper on both metrics",
    )
    st.caption("Per dataset, how many of the four horizons land within 0.005 of the paper on both metrics (ETTh1 as 3-seed mean).")
    st.info(
        "Weather, Electricity and Traffic were not run, and no paper-level reproduction is claimed. "
        "See the *Analysis* page for the full list of what is missing.",
        title="Scope",
    )
