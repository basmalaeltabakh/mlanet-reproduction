import pandas as pd
import streamlit as st

from lib import DATASET_ORDER, HORIZONS, TARGET_TOLERANCE, comparison, load_runs

runs = load_runs()
if runs.empty:
    st.error("No run results found in `runs/`.")
    st.stop()

st.caption(
    "Standardised scale, look-back 720. Paper values are Table 3 (mLANet). Our numbers are the test error of the "
    "best-validation checkpoint; nothing was tuned on test data."
)

basis = st.segmented_control(
    "ETTh1 basis", ["3-seed mean", "seed 2023"], default="3-seed mean", required=True, key="basis",
    help="ETTh1 was run with seeds 2023, 2024 and 2025. The other datasets only have seed 2023, "
         "so 'seed 2023' puts every dataset on the same footing.",
)
df = comparison(runs, basis)

m = st.container(horizontal=True)
m.metric("Within ±0.005 (MSE and MAE)", f"{int(df['within'].sum())} of {len(df)}", border=True,
         help="An initial comparison target, not a pass/fail rule.")
m.metric("Mean |gap| in MSE", f"{df['d_mse'].abs().mean():.4f}", border=True)
m.metric("Mean |gap| in MAE", f"{df['d_mae'].abs().mean():.4f}", border=True)
m.metric("Largest gap", f"{df[['d_mse', 'd_mae']].abs().max().max():.4f}", border=True)
m.metric("Mean signed gap in MSE", f"{df['d_mse'].mean():+.4f}", border=True,
         help="Positive means we are worse than the paper on average, negative better.")

st.subheader("Gap to the paper in every configuration")
metric = st.segmented_control("Metric", ["MSE", "MAE"], default="MSE", required=True, key="gap_metric")
col = "d_mse" if metric == "MSE" else "d_mae"
gap = pd.DataFrame({
    "config": df["config"],
    "Inside ±0.005": [v if abs(v) <= TARGET_TOLERANCE else None for v in df[col]],
    "Outside ±0.005": [v if abs(v) > TARGET_TOLERANCE else None for v in df[col]],
})
st.echarts_chart(
    {
        "legend": {},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
        "dataset": {"source": gap},
        "xAxis": {"type": "category", "axisLabel": {"rotate": 45}},
        "yAxis": {"name": f"{metric} gap (ours minus paper)"},
        "series": [
            {"type": "bar", "stack": "gap", "encode": {"x": "config", "y": "Inside ±0.005"},
             "markLine": {"silent": True, "symbol": "none", "data": [{"yAxis": TARGET_TOLERANCE}, {"yAxis": -TARGET_TOLERANCE}]}},
            {"type": "bar", "stack": "gap", "encode": {"x": "config", "y": "Outside ±0.005"}},
        ],
    },
    height=380,
    alt=f"{metric} gap to the paper for each dataset and horizon; dashed lines mark plus and minus 0.005",
)
st.caption("Below zero means our error is lower than the paper's. The dashed lines are the ±0.005 target.")

st.subheader("Side by side")
ds = st.segmented_control("Dataset", DATASET_ORDER, default="ETTh1", required=True, key="ds")
sub = df[df["dataset"] == ds]
c1, c2 = st.columns(2, gap="large")
for box, name, ours, paper in ((c1, "MSE", "mse", "paper_mse"), (c2, "MAE", "mae", "paper_mae")):
    src = pd.DataFrame({"horizon": sub["horizon"].astype(str), "Ours": sub[ours], "Paper": sub[paper]})
    with box:
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
                "dataset": {"source": src},
                "xAxis": {"type": "category", "name": "horizon"},
                "yAxis": {"name": name, "min": "dataMin"},
                "series": [{"type": "line", "encode": {"x": "horizon", "y": "Ours"}},
                           {"type": "line", "encode": {"x": "horizon", "y": "Paper"}}],
            },
            height=300,
            alt=f"{name} on {ds} for horizons 96 to 720, ours against the paper",
        )

st.subheader("All numbers")
table = df.assign(Within=df["within"].map({True: "yes", False: "no"}))[
    ["dataset", "horizon", "runs", "mse", "paper_mse", "d_mse", "mae", "paper_mae", "d_mae", "Within"]
]
st.dataframe(
    table, hide_index=True, width="stretch",
    column_config={
        "dataset": "Dataset", "horizon": "Horizon", "runs": st.column_config.NumberColumn("Runs", help="Seeds averaged"),
        "mse": st.column_config.NumberColumn("MSE (ours)", format="%.4f"),
        "paper_mse": st.column_config.NumberColumn("MSE (paper)", format="%.3f"),
        "d_mse": st.column_config.NumberColumn("Gap MSE", format="%+.4f"),
        "mae": st.column_config.NumberColumn("MAE (ours)", format="%.4f"),
        "paper_mae": st.column_config.NumberColumn("MAE (paper)", format="%.3f"),
        "d_mae": st.column_config.NumberColumn("Gap MAE", format="%+.4f"),
    },
    alt="Our test MSE and MAE against the paper for each dataset and horizon, with the gap and whether it is within 0.005",
)

with st.expander("ETTh1 across seeds"):
    e = runs[(runs["dataset"] == "ETTh1") & (runs["evidence"] == "primary_reproduction")]
    piv = e.pivot_table(index="pred_len", columns="seed", values="mse").rename_axis("Horizon")
    piv["std"] = piv.std(axis=1)
    piv.columns = [str(c) for c in piv.columns]
    st.write("Test MSE by seed. The spread is largest at horizon 720, where the 3-seed mean is well above the paper.")
    st.dataframe(piv.reset_index(), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(str(c), format="%.4f") for c in piv.columns},
                 alt="ETTh1 test MSE for seeds 2023, 2024 and 2025 per horizon, with standard deviation")

with st.expander("Optional experiment: 8 heads, block size 8"):
    o = runs[runs["evidence"] == "optional_experiment"][["pred_len", "params", "mse", "mae"]]
    p = runs[(runs["dataset"] == "ETTh1") & (runs["evidence"] == "primary_reproduction") & (runs["seed"] == 2023)][["pred_len", "params", "mse", "mae"]]
    both = p.merge(o, on="pred_len", suffixes=(" primary", " 8/8"))
    st.write("ETTh1, seed 2023 only. The 8/8 variant matches the paper's parameter count but at this one seed and horizon the accuracy difference is too small to call.")
    st.dataframe(both, hide_index=True, width="stretch",
                 alt="ETTh1 seed 2023 primary versus 8 heads block 8: parameter count, MSE and MAE per horizon")
