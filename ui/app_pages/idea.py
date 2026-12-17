import streamlit as st

st.caption("A plain-language tour of the model, as implemented from the authors' released code.")

st.subheader("The problem")
st.markdown(
    "A multivariate series is a table with one column per variable (7 for ETT, 21 for Weather, 321 for Electricity, "
    "862 for Traffic). The model gets the last 720 rows and must output the next *H* rows for every variable. "
    "Long horizons are hard because errors accumulate and slow patterns (days, weeks) hide behind fast noise."
)

st.subheader("How data flows through mLANet")
st.mermaid_chart(
    """
flowchart LR
    A["Input window<br/>720 steps x N variables"] --> B["RevIN<br/>normalise each variable"]
    B --> C["Pyramidal RNN embedding<br/>GRUs at several window sizes"]
    C --> D["x_e: N tokens<br/>one 512-d vector per variable"]
    D --> E["AECCM<br/>global-context gate"]
    D --> F["mLSTM, pass 1<br/>matrix-memory recurrence"]
    E --> M(("×"))
    F --> M
    M --> R["add x_e<br/>(residual)"]
    R --> MO["m_o"]
    MO --> LN["LayerNorm"]
    MO --> F2["same mLSTM, pass 2<br/>shared weights"]
    LN --> S["sum, plus x_e"]
    F2 --> S
    S --> G["Dropout 0.4"]
    G --> H["Linear 512 to H"]
    H --> I["RevIN inverse<br/>restore the scale"]
    I --> J["Forecast<br/>H steps x N variables"]
""",
    alt="mLANet pipeline: normalise, embed each variable, then AECCM and mLSTM read the embedding in parallel and "
        "their outputs are multiplied; a residual, LayerNorm and a second pass of the same mLSTM follow, then the "
        "linear head and undoing the normalisation",
)
st.caption(
    "AECCM and the first mLSTM pass read the same embedding x_e side by side; the AECCM output gates the mLSTM "
    "output element-wise: m_o = mLSTM(x_e) * AECCM(x_e) + x_e. The output is Dropout(LayerNorm(m_o) + mLSTM(m_o) + x_e)."
)

st.subheader("The building blocks")
st.dataframe(
    [
        {"Block": "RevIN", "What it does": "Standardises each variable per window, then undoes it at the end, so the model sees stable inputs even when the level drifts."},
        {"Block": "Pyramidal RNN embedding", "What it does": "Runs small GRUs over windows of several sizes (e.g. 24, 48, 72, 144 steps) and merges them, so each variable becomes one 512-number summary of its last 720 steps at multiple time scales."},
        {"Block": "AECCM", "What it does": "A lightweight block (global context pooling, a small convolution and attention-style gating) that re-weights the token features."},
        {"Block": "mLSTM", "What it does": "The xLSTM matrix-memory cell: exponential gates and a matrix state that stores key-value pairs, which gives more capacity than a classic LSTM. It is computed in parallel form during training."},
        {"Block": "Linear head", "What it does": "Maps each variable's 512-number summary directly to its H future values."},
    ],
    hide_index=True, width="stretch",
    alt="Table of the five model blocks and what each one does",
)

st.subheader("Two things worth knowing")
c1, c2 = st.columns(2, gap="large")
with c1:
    with st.container(border=True):
        st.markdown(
            "**The recurrence runs across variables, not time.** "
            "Time is summarised by the embedding. The mLSTM then reads the variables as a sequence, "
            "so the order of the columns in the dataset matters. The paper describes it as modelling temporal "
            "continuity; the released code does something different."
        )
with c2:
    with st.container(border=True):
        st.markdown(
            "**One mLSTM, used twice.** The paper speaks of stacked layers; in the released code the same layer "
            "(same weights) is applied twice. That is why the model stays small, and our parameter count confirms it "
            "(two independent layers would give about 2.4 million)."
        )

st.caption(
    "Which parts of this describe the paper, and which describe the released code, is tracked in the "
    "discrepancy register on the *Analysis* page."
)
