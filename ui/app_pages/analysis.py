import pandas as pd
import streamlit as st

from lib import EXTRA_PARAMS_8_8, HORIZONS, PAPER_TABLE4_ETTH1, comparison, load_runs, lr_type3

runs = load_runs()

st.caption("What we learned from reading the paper against its released code, and from running the model.")

st.subheader("Main findings")
if not runs.empty:
    cmp_ = comparison(runs, "seed 2023")
    st.markdown(
        f"1. **Close, not identical.** On the 16 ETT configurations (one seed each), {int(cmp_['within'].sum())} are "
        f"within ±0.005 of the paper on both metrics. The mean gap is {cmp_['d_mse'].abs().mean():.4f} in MSE and the "
        f"largest is {cmp_[['d_mse', 'd_mae']].abs().max().max():.3f}."
    )
st.markdown(
    "2. **No systematic bias.** We are better than the paper on ETTm1 and slightly worse on parts of ETTm2 and ETTh2, "
    "so the gaps look like run-to-run and protocol differences rather than a flaw in the implementation. "
    "This is a reading of the pattern, not something we tested.\n"
    "3. **Horizon 720 is the least stable.** On ETTh1 the three seeds differ by up to 0.027 in MSE, and the checkpoint "
    "chosen by early stopping varies a lot (best epoch from 5 to 129 across runs).\n"
    "4. **The paper and its own code disagree in many places.** We followed the code, and list the differences below."
)

if not runs.empty:
    per = cmp_.groupby("dataset").agg(mse=("d_mse", lambda x: x.abs().mean()), mae=("d_mae", lambda x: x.abs().mean())).reset_index()
    per.columns = ["dataset", "Mean |gap| MSE", "Mean |gap| MAE"]
    st.echarts_chart(
        {"legend": {}, "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"}, "dataset": {"source": per},
         "xAxis": {"type": "category"}, "yAxis": {"name": "mean |gap| to the paper"},
         "series": [{"type": "bar", "encode": {"x": "dataset", "y": "Mean |gap| MSE"},
                     "markLine": {"silent": True, "symbol": "none", "data": [{"yAxis": 0.005}]}},
                    {"type": "bar", "encode": {"x": "dataset", "y": "Mean |gap| MAE"}}]},
        height=300,
        alt="Average absolute gap to the paper per dataset, seed 2023: ETTh2 and ETTm2 are closest, ETTm1 and ETTh1 further, all within about 0.01",
    )
    st.caption("Average distance from the paper's Table 3 per dataset (seed 2023, all four horizons). The dashed line is 0.005.")

st.subheader("Paper versus released code")
st.write("We found 13 places where the paper's text, figures or tables do not match what the released code does.")
reg = pd.DataFrame(
    [
        ("D1", "Stacks several mLSTM layers", "One layer applied twice with shared weights", "Architecture, parameter count"),
        ("D2", "mLSTM models temporal continuity", "Recurrence and causal mask run over the variable axis", "Meaning of the model"),
        ("D3", "AECCM captures local dependencies between time and features", "Acts on the embedding; the 3x3 convolution sees a 1x1 map, so only its centre tap matters", "Meaning of the module"),
        ("D4", "Figure 1: second mLSTM comes after LayerNorm", "Second mLSTM reads the value before LayerNorm", "Data flow"),
        ("D5", "Figure 2: block size 8, 8 heads", "Scripts use block size 4, 4 heads (but Table 4's parameter counts match 8/8)", "Hyperparameters"),
        ("D6", "No dropout value given", "0.4 is hard-coded", "Regularisation"),
        ("D7", "Script options for ratio, channels", "Ignored; values hard-coded", "Hyperparameters"),
        ("D8", "Equations (4), (6), (9), (10)", "Numerically stabilised form with extra scaling", "Equations"),
        ("D9", "ETTm sampled every 5 minutes", "ETTm is 15-minute data (authors' own script comment)", "Documentation error"),
        ("D10", "Electricity: 22 records per day (script comment)", "Standard file is hourly, 24 per day", "Window choice"),
        ("D11", "AECCM significantly improves accuracy", "Their Table 6: the variant without it is as good or better on ETTm2", "Strength of the claim"),
        ("D12", "Best on all seven datasets", "PRformer beats mLANet on Traffic and Electricity in the paper's own tables", "Strength of the claim"),
        ("D13", "Baselines in Table 2 use look-back 96", "mLANet uses 720 (660 for Electricity)", "Fairness of comparison"),
    ],
    columns=["#", "Paper says", "Released code does", "Affects"],
)
st.dataframe(reg, hide_index=True, width="stretch",
             alt="Thirteen differences between the paper and its released code, each with what the paper says and what the code does")

st.subheader("The parameter-count puzzle")
c1, c2, c3 = st.columns(3)
c1.metric("Paper (Table 4, ETTh1-96)", "1.64 M", border=True)
c2.metric("Ours, 4 heads / block 4", "1.620 M", border=True, help="Matches our hand count exactly (1,620,468).")
c3.metric("Ours, 8 heads / block 8", "1.639 M", border=True, help="1,638,908 parameters.")
st.markdown(
    "The paper's Figure 2 says 8 heads and block size 8, but the released scripts use 4 and 4. "
    "Counting parameters by hand, **the 8/8 setting reproduces all 12 entries of the paper's Table 4, and 4/4 reproduces none.** "
    "So the paper's numbers were probably produced with 8/8. We still keep 4/4 as the primary setting because it is what "
    "the released scripts run, and we ran 8/8 as a separate labelled experiment. At horizon 96 with one seed, the two give "
    "almost the same error. This remains an open question: we did not change the architecture to force a match."
)

prim44 = runs[(runs["dataset"] == "ETTh1") & (runs["evidence"] == "primary_reproduction") & (runs["seed"] == 2023)].set_index("pred_len")["params"]
if not prim44.empty:
    pc = pd.DataFrame({
        "horizon": [str(h) for h in HORIZONS],
        "Paper (Table 4)": [PAPER_TABLE4_ETTH1[h] for h in HORIZONS],
        "Ours 4/4 (measured)": [round(prim44[h] / 1e6, 3) for h in HORIZONS],
        "Ours 8/8 (4/4 + 18,440)": [round((prim44[h] + EXTRA_PARAMS_8_8) / 1e6, 3) for h in HORIZONS],
    })
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": "%.3f"},
            "dataset": {"source": pc},
            "xAxis": {"type": "category", "name": "horizon"},
            "yAxis": {"name": "parameters (millions)", "min": 1.5},
            "series": [{"type": "bar", "encode": {"x": "horizon", "y": c}} for c in pc.columns[1:]],
        },
        height=340,
        alt="ETTh1 model size in millions of parameters per horizon: the paper's Table 4 sits with the 8 heads variant, about 0.02 above the 4 heads setting",
    )
    st.caption("4/4 is measured from our runs. 8/8 adds exactly 18,440 parameters at every horizon (measured at horizon 96, and for the other horizons in the report notebook).")

st.subheader("Cost on a free GPU")
if not runs.empty:
    cost = (runs[runs["evidence"] == "primary_reproduction"].groupby("dataset")
            .agg(runs=("mse", "size"), avg_minutes=("minutes", "mean"), peak_gb=("peak_gb", "max"))
            .reset_index())
    st.dataframe(cost, hide_index=True, width="stretch",
                 column_config={"dataset": "Dataset", "runs": "Runs",
                                "avg_minutes": st.column_config.NumberColumn("Average minutes per run", format="%.1f"),
                                "peak_gb": st.column_config.NumberColumn("Peak GPU memory (GB)", format="%.2f")},
                 alt="Average training minutes per run and peak GPU memory for each dataset")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.echarts_chart(
            {"tooltip": {"trigger": "axis", "valueFormatter": "%.1f"},
             "dataset": {"source": cost[["dataset", "avg_minutes"]]},
             "xAxis": {"type": "category"}, "yAxis": {"name": "minutes per run"},
             "series": [{"type": "bar", "encode": {"x": "dataset", "y": "avg_minutes"}}]},
            height=280,
            alt="Average training minutes per run on the free GPU: the 15-minute ETTm datasets take several times longer than the hourly ETTh datasets")
    with c2:
        st.echarts_chart(
            {"tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
             "dataset": {"source": cost[["dataset", "peak_gb"]]},
             "xAxis": {"type": "category"}, "yAxis": {"name": "peak GPU memory (GB)"},
             "series": [{"type": "bar", "encode": {"x": "dataset", "y": "peak_gb"}}]},
            height=280,
            alt="Peak GPU memory per dataset: about 0.8 GB for ETTh and about 3.8 GB for ETTm")

st.subheader("Training recipe")
c1, c2 = st.columns(2, gap="large")
with c1:
    st.markdown(
        "- **Optimiser:** Adam, base learning rate 1e-4 (5e-4 for Electricity).\n"
        "- **Loss:** MAE on the standardised scale.\n"
        "- **Schedule:** constant for 3 epochs, then x0.9 per epoch (`type3`).\n"
        "- **Early stopping:** on validation MAE, patience 50 for ETTh1, counting from epoch 5 (epoch 1 for Weather); a tie counts as an improvement.\n"
        "- **Test:** once, on the best-validation checkpoint."
    )
with c2:
    lr = pd.DataFrame({"epoch": list(range(1, 101)), "lr": [lr_type3(1e-4, e) for e in range(1, 101)]})
    st.echarts_chart(
        {"tooltip": {"trigger": "axis"}, "dataset": {"source": lr},
         "xAxis": {"type": "value", "name": "epoch", "min": 1}, "yAxis": {"type": "log", "name": "learning rate"},
         "series": [{"type": "line", "showSymbol": False, "encode": {"x": "epoch", "y": "lr"}}]},
        height=260,
        alt="The type3 learning-rate schedule: flat for three epochs, then falling by ten percent per epoch")

st.subheader("How we kept it honest")
st.markdown(
    "- The test set was used once per run, on the checkpoint chosen by validation error. No seed, checkpoint or setting was picked by looking at test results.\n"
    "- Seed 2023 was fixed as primary before any result existed; ETTh1 also has seeds 2024 and 2025.\n"
    "- Every result is labelled `primary_reproduction`, `optional_experiment` or `smoke_test`.\n"
    "- Gaps above 0.005 are reported as gaps, not tuned away."
)

st.subheader("What we did not do")
st.warning(
    "- **Weather, Electricity and Traffic were not run.** The data was checked, but the runs were not completed in time, "
    "and the memory needed for Traffic and Electricity on a free GPU is unknown.\n"
    "- **One seed for ETTh2, ETTm1 and ETTm2.** The paper does not say how many runs its numbers average, so a single run is not a perfectly like-for-like comparison.\n"
    "- **No ablations** of the model parts, and no run of the authors' own code for a side-by-side check.\n"
    "- **Causes of the individual gaps are not identified.**",
    title="Limits of this reproduction",
)
