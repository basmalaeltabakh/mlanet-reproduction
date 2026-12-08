import pandas as pd
import streamlit as st

from lib import DATASET_ORDER, TARGET_TOLERANCE, comparison, load_log, load_runs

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

metric = st.segmented_control("Metric", ["MSE", "MAE"], default="MSE", required=True, key="gap_metric")
col, ours_col, paper_col = (("d_mse", "mse", "paper_mse") if metric == "MSE" else ("d_mae", "mae", "paper_mae"))

# ------------------------------------------------------------------ gap per configuration
st.subheader("Gap to the paper in every configuration")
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

# ------------------------------------------------------------------ heatmap + parity
c1, c2 = st.columns(2, gap="large")
with c1:
    st.subheader("Gap heatmap")
    hm = pd.DataFrame({"horizon": df["horizon"].astype(str), "dataset": df["dataset"], "gap": df[col].round(4)})
    st.echarts_chart(
        {
            "tooltip": {"position": "top"},
            "dataset": {"source": hm},
            "xAxis": {"type": "category", "name": "horizon"},
            "yAxis": {"type": "category", "data": DATASET_ORDER},
            "visualMap": {"min": -0.01, "max": 0.01, "dimension": "gap", "calculable": True, "orient": "horizontal",
                          "left": "center", "bottom": 0, "inRange": {"color": ["#2a9d8f", "#f3f3f3", "#e76f51"]}},
            "grid": {"bottom": 70},
            "series": [{"type": "heatmap", "encode": {"x": "horizon", "y": "dataset", "value": "gap"},
                        "label": {"show": True}}],
        },
        height=340,
        alt=f"Heatmap of the {metric} gap to the paper by dataset and horizon; green is better than the paper, red worse",
    )
    st.caption("Green: our error is lower than the paper's. Red: higher. The numbers are the gaps.")
with c2:
    st.subheader("Ours against the paper")
    pts = pd.DataFrame({"config": df["config"], "paper": df[paper_col], "ours": df[ours_col]})
    lo = round(float(min(pts["paper"].min(), pts["ours"].min())) - 0.01, 2)
    hi = round(float(max(pts["paper"].max(), pts["ours"].max())) + 0.01, 2)
    st.echarts_chart(
        {
            "tooltip": {"trigger": "item"},
            "dataset": {"source": pts},
            "xAxis": {"type": "value", "name": f"paper {metric}", "min": lo, "max": hi},
            "yAxis": {"type": "value", "name": f"ours {metric}", "min": lo, "max": hi},
            "series": [
                {"type": "scatter", "symbolSize": 10, "encode": {"x": "paper", "y": "ours", "tooltip": ["config", "paper", "ours"]}},
                {"type": "line", "data": [[lo, lo], [hi, hi]], "showSymbol": False, "silent": True,
                 "lineStyle": {"type": "dashed", "width": 1}, "tooltip": {"show": False}},
            ],
        },
        height=340,
        alt=f"Our {metric} against the paper's for each configuration; points on the dashed diagonal match exactly",
    )
    st.caption("A point on the dashed diagonal would match the paper exactly.")

# ------------------------------------------------------------------ per dataset lines
st.subheader("Side by side, by dataset")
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
                           {"type": "line", "lineStyle": {"type": "dashed"}, "encode": {"x": "horizon", "y": "Paper"}}],
            },
            height=300,
            alt=f"{name} on {ds} for horizons 96 to 720, ours against the paper",
        )

# ------------------------------------------------------------------ training curves
st.subheader("How training went")
prim = runs[runs["evidence"] == "primary_reproduction"].sort_values(["dataset", "pred_len", "seed"])
choice = st.selectbox("Run", prim["run"].tolist(), index=prim["run"].tolist().index("ETTh1_H96_seed2023")
                      if "ETTh1_H96_seed2023" in prim["run"].values else 0,
                      help="Training and validation error per epoch for any finished primary run.")
log = load_log(choice)
best = int(prim.loc[prim["run"] == choice, "best_epoch"].iloc[0])
c1, c2 = st.columns(2, gap="large")
with c1:
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
            "dataset": {"source": log[["epoch", "train_mae", "val_mae"]]},
            "xAxis": {"type": "value", "name": "epoch", "min": 1},
            "yAxis": {"name": "MAE (standardised)", "min": "dataMin"},
            "series": [
                {"type": "line", "name": "train_mae", "showSymbol": False, "encode": {"x": "epoch", "y": "train_mae"}},
                {"type": "line", "name": "val_mae", "showSymbol": False, "encode": {"x": "epoch", "y": "val_mae"},
                 "markLine": {"silent": True, "symbol": "none", "data": [{"xAxis": best, "name": "best epoch"}],
                              "label": {"formatter": "best epoch {c}"}}},
            ],
        },
        height=320,
        alt=f"Training and validation MAE per epoch for {choice}; the line marks the epoch chosen by validation error",
    )
    st.caption(f"The checkpoint from epoch {best} (lowest validation error) is the one tested.")
with c2:
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": log[["epoch", "lr"]]},
            "xAxis": {"type": "value", "name": "epoch", "min": 1},
            "yAxis": {"type": "log", "name": "learning rate"},
            "series": [{"type": "line", "showSymbol": False, "encode": {"x": "epoch", "y": "lr"}}],
        },
        height=320,
        alt=f"Learning rate per epoch for {choice}, constant for three epochs then decaying by 0.9 each epoch",
    )
    st.caption("Constant for three epochs, then multiplied by 0.9 each epoch (the released `type3` schedule).")

# ------------------------------------------------------------------ all numbers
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

# ------------------------------------------------------------------ seeds
st.subheader("ETTh1 across seeds")
e = runs[(runs["dataset"] == "ETTh1") & (runs["evidence"] == "primary_reproduction")]
piv = e.pivot_table(index="pred_len", columns="seed", values=("mse" if metric == "MSE" else "mae"))
piv.columns = [f"seed {c}" for c in piv.columns]
piv["Paper"] = [dict(zip(df[df["dataset"] == "ETTh1"]["horizon"], df[df["dataset"] == "ETTh1"][paper_col])).get(h) for h in piv.index]
wide = piv.reset_index().rename(columns={"pred_len": "horizon"})
wide["horizon"] = wide["horizon"].astype(str)
seed_cols = [c for c in wide.columns if c.startswith("seed")]
st.echarts_chart(
    {
        "legend": {},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
        "dataset": {"source": wide},
        "xAxis": {"type": "category", "name": "horizon"},
        "yAxis": {"name": metric, "min": "dataMin"},
        "series": [{"type": "bar", "encode": {"x": "horizon", "y": c}} for c in seed_cols]
                  + [{"type": "line", "symbolSize": 10, "encode": {"x": "horizon", "y": "Paper"}}],
    },
    height=340,
    alt=f"ETTh1 test {metric} for seeds 2023, 2024 and 2025 at each horizon with the paper value as a line; seeds spread most at 720",
)
st.caption("The seeds differ most at horizon 720, where the 3-seed mean is also furthest from the paper.")
spread = piv[seed_cols].agg(["min", "max", "std"], axis=1).rename_axis("Horizon").reset_index()
with st.expander("Seed spread table"):
    st.dataframe(spread, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(c, format="%.4f") for c in ("min", "max", "std")},
                 alt="Minimum, maximum and standard deviation of ETTh1 test error across seeds for each horizon")

with st.expander("Optional experiment: 8 heads, block size 8"):
    o = runs[runs["evidence"] == "optional_experiment"][["pred_len", "params", "mse", "mae"]]
    p = runs[(runs["dataset"] == "ETTh1") & (runs["evidence"] == "primary_reproduction") & (runs["seed"] == 2023)][["pred_len", "params", "mse", "mae"]]
    both = p.merge(o, on="pred_len", suffixes=(" primary", " 8/8"))
    st.write("ETTh1, seed 2023 only. The 8/8 variant matches the paper's parameter count but at this one seed and horizon the accuracy difference is too small to call.")
    st.dataframe(both, hide_index=True, width="stretch",
                 alt="ETTh1 seed 2023 primary versus 8 heads block 8: parameter count, MSE and MAE per horizon")
