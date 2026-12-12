"""Generate notebooks/mlanet_report.ipynb: the self-contained, explained report notebook (no shell magics).

    python scripts/make_report_notebook.py
    python -m jupyter nbconvert --to notebook --execute --inplace notebooks/mlanet_report.ipynb
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

CELLS: list[tuple[str, str]] = []


def md(s: str) -> None:
    CELLS.append(("markdown", s.strip("\n")))


def code(s: str) -> None:
    CELLS.append(("code", s.strip("\n")))


# ----------------------------------------------------------------------------------------------- 0. front matter
md(r'''
# mLANet reproduction: explained report notebook

**Paper:** *mLANet: An efficient recurrent neural network for long-term time series forecasting*, Jihua Jiang, Bin Jiang, Yong Wang, Duoqian Miao,
*Knowledge-Based Systems* 325 (2025) 113971, [doi:10.1016/j.knosys.2025.113971](https://doi.org/10.1016/j.knosys.2025.113971).

**Live presentation app:** [mlanet.streamlit.app](https://mlanet.streamlit.app/) (the paper, the idea, our results against the paper, and the analysis, with interactive charts).

This notebook documents the whole project in one place: what the paper claims, how the model works, how we implemented it independently in PyTorch,
how we checked the implementation, how we trained it, how our numbers compare with the paper's, and what we could not do.
Code cells are live: they import the project's own code from `src/` and read the real run results from `runs/`, so every number printed here is computed, not typed in.

## Contents
1. The paper
2. The model idea in plain language
3. Our implementation (module by module, with checks)
4. Data and evaluation protocol
5. Verification (unit tests and a tiny training run)
6. Results against the paper
7. Analysis: paper versus released code, the parameter-count puzzle, cost
8. Limits and what was not done
9. How to reproduce (locally and on Kaggle)
10. References and file index

## How to read the results honestly
Every run in `runs/*/metrics.json` carries an **evidence label**:

| Label | Meaning |
|---|---|
| `primary_reproduction` | the released-code behaviour, full training, the number we compare with the paper |
| `optional_experiment` | a clearly separate variant (for example 8 heads / block size 8) that never replaces the primary setting |
| `smoke_test` | a tiny run that only checks that the pipeline works; never a result |

Rules we followed: the test set is used once per run, on the checkpoint chosen by validation error; seed 2023 was fixed as primary before any result existed;
no seed, checkpoint or hyper-parameter was chosen by looking at test results; gaps larger than the initial ±0.005 target are reported, not tuned away.
**Nothing in this notebook claims a paper-level reproduction.**

Two switches below let you skip the slow cells: `RUN_TESTS` (about 1 to 2 minutes) and `RUN_SMOKE` (about 30 seconds, needs the ETT data).
''')

code(r'''
import os, sys, json, inspect, subprocess, tempfile, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

# locate the repository root (this notebook lives in notebooks/, but works from anywhere inside the repo)
here = Path.cwd().resolve()
REPO = next((p for p in [here, *here.parents] if (p / "src" / "model.py").exists()), None)
assert REPO is not None, "Open this notebook inside the repository: it needs src/ and runs/."
sys.path.insert(0, str(REPO)); os.chdir(REPO)

import numpy as np, pandas as pd, torch, yaml
import matplotlib.pyplot as plt
from IPython.display import display
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
torch.manual_seed(0)

RUN_TESTS = True     # run the unit tests inside the notebook (needs pytest)
RUN_SMOKE = True     # tiny CPU training run (needs data/ETT-small/ETTh1.csv)

DATA_ETT = REPO / "data" / "ETT-small"
print("repository :", REPO)
print("python     :", sys.version.split()[0], "| torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
print("ETT data   :", "present" if (DATA_ETT / "ETTh1.csv").exists() else "not found (data-dependent cells will be skipped)")
print("run results:", len(list((REPO / "runs").glob("*/metrics.json"))), "metrics.json files")
''')

# ----------------------------------------------------------------------------------------------- 1. paper
md(r'''
## 1. The paper

| Item | Value |
|---|---|
| Title | mLANet: An efficient recurrent neural network for long-term time series forecasting |
| Authors | Jihua Jiang, Bin Jiang, Yong Wang, Duoqian Miao |
| Venue | *Knowledge-Based Systems* (Elsevier), volume 325, article 113971 |
| Year | 2025 (published online 2025-09-05) |
| DOI | [10.1016/j.knosys.2025.113971](https://doi.org/10.1016/j.knosys.2025.113971) |
| Authors' code | [github.com/jiangjihua8/mLANet](https://github.com/jiangjihua8/mLANet) |

**Task.** Long-term multivariate forecasting: given the last 720 time steps of every variable, predict the next 96, 192, 336 or 720 steps.
Errors are reported as MSE and MAE on standardised data.

**The argument.** Transformers struggle to represent causality and gradual evolution in time series, while classic RNNs struggle with long-range dependencies.
The authors build a recurrent model around the **mLSTM** (the matrix-memory cell of xLSTM) and a convolution-and-attention module they call **AECCM**.

**The paper's main claims.** (1) state-of-the-art accuracy on seven public datasets (ETTh1, ETTh2, ETTm1, ETTm2, Weather, Electricity, Traffic); (2) a small model (about 1.6 million parameters).
We test the accuracy claim on the four ETT datasets (section 8 lists what was not run) and the size claim by counting parameters.

**How the venue is rated.** *Knowledge-Based Systems* is listed in the first quartile (Q1) by the aggregators we checked; a 2025 Scopus rating on a university research portal gives CiteScore 13.7
(other aggregators list about 12) and SJR between 1.75 and 1.93 depending on source and year. We could not verify a current Clarivate impact factor (the only figure found was for 2020, about 8.0).
These metrics come from third-party aggregators and vary by source and year, so quote Scopus, SCImago or Clarivate directly in a formal document.

**Where the material came from.**
- the paper itself (Elsevier);
- the authors' released code, read as a *specification of behaviour* wherever the paper and the code disagree. Our implementation is written independently and does not copy it;
- the xLSTM paper, from which the mLSTM equations were derived independently;
- the PRformer baseline, whose pyramidal embedding mLANet reuses;
- the datasets: ETT from the original ETDataset repository (licence CC BY-ND 4.0, cite the Informer paper); Weather, Electricity and Traffic from the standard benchmark archive.
''')

# ----------------------------------------------------------------------------------------------- 2. idea
md(r'''
## 2. The model idea in plain language

A multivariate series is a table with one column per variable (7 for ETT, 21 for Weather, 321 for Electricity, 862 for Traffic).
The model receives a window of 720 rows and returns the next *H* rows for every variable.

```
input window (B, 720, N)                       B = batch, N = number of variables
   |  RevIN: standardise every variable inside the window
   v
Pyramidal RNN embedding (PRE): strided convolutions + small GRUs at several scales, merged
   |  -> x: one 512-number token per variable         (B, N, 512)
   v
x goes, in parallel, into two branches:
   |  a     = AECCM(x)                                 global-context gate        (B, N, 512)
   |  m     = mLSTM(x)                                 matrix-memory cell over the N tokens
   v
   |  m_out = m * a + x                                AECCM gates the mLSTM output, plus a residual
   |  out   = dropout( LayerNorm(m_out) + mLSTM(m_out) + x )      <- the SAME mLSTM weights are used twice
   v
Linear 512 -> H   (one forecast vector per variable)
   |  RevIN inverse: restore the original scale
   v
forecast (B, H, N)
```

Three things in this picture are easy to get wrong, and each is a place where the **paper and its released code disagree** (full list in section 7):

1. **One mLSTM, used twice.** The paper speaks of stacked layers; the code applies the same layer twice with shared weights. Our parameter count confirms it (section 3).
2. **The recurrence runs across variables, not across time.** Time is summarised by the embedding; the mLSTM then reads the variables as a sequence, so the order of the dataset columns matters.
3. **The second mLSTM reads the tensor before LayerNorm.** Figure 1 of the paper shows it after LayerNorm.

We follow the released code for the *primary* reproduction and never call it "paper-faithful" where the two differ.
''')

# ----------------------------------------------------------------------------------------------- 3. implementation
md(r'''
## 3. Our implementation

| File | Role |
|---|---|
| `src/revin.py` | reversible instance normalisation |
| `src/embedding.py` | pyramidal RNN embedding (windows, GRUs, convolutions, upsampling) |
| `src/mlstm.py` | mLSTM: recurrent and parallel forms, block-diagonal projections, causal convolution, the layer |
| `src/aeccm.py` | the AECCM module |
| `src/model.py` | `ModelConfig` and `MLANet`, the full model |
| `src/data.py` | datasets, splits, scaler, windows |
| `src/train.py` | training loop, early stopping, learning-rate schedule, run directories, resume |
| `src/metrics.py` | MSE and MAE accumulation |
| `src/paper_results.py` | the paper's Table 3 numbers, used only for comparison |

### 3.1 The whole model, and its size
We build the model for ETTh1 at horizon 96 (7 variables, look-back 720, d_model 512) and count parameters per component.
''')

code(r'''
from src.model import ModelConfig, MLANet

etth1 = yaml.safe_load(open(REPO / "configs" / "etth1.yaml", encoding="utf-8"))

def make_cfg(pred_len=96, enc_in=7, **override):
    """ETTh1 model settings from configs/etth1.yaml (released-script values) plus overrides."""
    return ModelConfig.from_dict({**etth1["model"], "seq_len": 720, "pred_len": pred_len, "enc_in": enc_in, **override})

def n_params(module):
    return sum(p.numel() for p in module.parameters())

model = MLANet(make_cfg())
parts = pd.DataFrame([(name, type(mod).__name__, n_params(mod)) for name, mod in model.named_children()],
                     columns=["component", "class", "parameters"])
parts.loc[len(parts)] = ["TOTAL", "", n_params(model)]
display(parts)

assert n_params(model) == 1_620_468, "the hand-computed count in docs/ARCHITECTURE.md section 8"
print("matches the hand count 1,620,468  (paper Table 4 reports 1.64 M)")
''')

md(r'''
**Reading the table.** The mLSTM block (about 0.81 M) and the embedding (about 0.76 M) hold almost all the parameters. There is only one `mlstm` entry because the second pass reuses it.
To confirm that the sharing is what the paper's size implies, we count the model again with two independent mLSTMs:
''')

code(r'''
independent = MLANet(make_cfg(share_weights=False))
print(f"shared mLSTM (primary)     : {n_params(model):>10,}  -> {n_params(model)/1e6:.3f} M")
print(f"two independent mLSTMs     : {n_params(independent):>10,}  -> {n_params(independent)/1e6:.3f} M")
print("paper Table 4 (ETTh1-96)   :  about 1.64 M, so the paper's size is only consistent with ONE shared mLSTM")
del independent
''')

md(r'''
### 3.2 A forward pass
A random batch goes through the model in evaluation mode (dropout off). The output must have shape `(B, H, N)` and be finite.
''')

code(r'''
model.eval()
x = torch.randn(2, 720, 7)
with torch.no_grad():
    y = model(x)
print("input :", tuple(x.shape), " (batch, look-back, variables)")
print("output:", tuple(y.shape), " (batch, horizon, variables)")
print("finite:", bool(torch.isfinite(y).all()))
''')

md(r'''
### 3.3 RevIN: reversible instance normalisation
Each variable is standardised inside every input window, the network works on the standardised values, and the forecast is scaled back with the same statistics.
This removes level and scale drift between windows. Below: after normalisation every variable has mean about 0 and standard deviation about 1; undoing it recovers the input.
''')

code(r'''
from src.revin import RevIN
print(inspect.getdoc(RevIN))

rv = RevIN(7)
raw = torch.randn(4, 720, 7) * torch.tensor([1, 5, 10, 0.1, 2, 3, 50.0]) + torch.tensor([0, 20, -30, 1, 5, 100, 1000.0])
xn, stats = rv.normalize(raw)
print("mean after normalise (per variable):", xn.mean(dim=1).abs().max().item())
print("std  after normalise (per variable):", xn.std(dim=1, unbiased=False).mean().item())
print("round-trip error                   :", (rv.denormalize(xn, stats) - raw).abs().max().item())
''')

md(r'''
### 3.4 Pyramidal RNN embedding (PRE)
The embedding turns each variable's 720 numbers into one 512-number token. It works on several scales (for ETTh1: windows of 24, 48, 72 and 144 steps, grouped into the chains `[24, 72, 144]` and `[24, 48]`).
Inside a chain, strided convolutions shorten the series step by step (720 -> 30 -> 10 -> 5 for chain `[24, 72, 144]`); a small GRU reads each of these maps and keeps its last hidden state.
The scales are merged from coarse to fine (each finer map is added to the upsampled coarsest map), and all GRU states are concatenated and projected to 512 numbers. The width of each GRU follows a rule from the released code, shown below.

*A finding from the implementation:* the released code multiplies each scale by a learnable "rate" passed through a softmax over a single element. That softmax is always 1, so the weights are constant and receive no gradient.
We reproduce this as released (it is inert) and keep a configurable alternative for an ablation.
''')

code(r'''
from src.embedding import split_windows, gru_widths, concat_width, PyramidalRNNEmbedding
windows = etth1["model"]["conv_windows"]
print("window chains        :", split_windows(windows))
print("GRU width per window :", gru_widths(windows, 512))
print("concatenated width   :", concat_width(windows, 512))

pre = PyramidalRNNEmbedding(windows, 512)
tokens = pre(torch.randn(2, 720, 7))
print("embedding output     :", tuple(tokens.shape), " -> one 512-d token per variable")
print("embedding parameters :", f"{n_params(pre):,}")
''')

md(r'''
### 3.5 The mLSTM
The mLSTM replaces the LSTM's vector memory with a **matrix memory** `C` that stores key-value pairs and is updated like a covariance, with exponential input gates:

$$C_t = f_t\,C_{t-1} + i_t\,v_t k_t^{\top},\qquad n_t = f_t\,n_{t-1} + i_t\,k_t,\qquad h_t = \frac{C_t\,q_t}{\max\{|n_t^{\top} q_t|,\,1\}}$$

We derived the equations independently from the xLSTM paper. Training uses an equivalent *parallel* form (xLSTM Appendix A.3, Eqs. 79 to 86) that computes all steps at once with a causal mask;
both forms use a numerical stabiliser (a running maximum `m`) so the exponentials never overflow. The check below confirms that our recurrent and parallel implementations agree,
and that the layer is **causal**: changing the last token cannot change earlier outputs.
''')

code(r'''
from src.mlstm import mlstm_recurrent, mlstm_parallel, MLSTMLayer
print(inspect.getsource(mlstm_parallel))

B, NH, S, DH = 2, 4, 9, 16
q, k, v = (torch.randn(B, NH, S, DH) for _ in range(3))
i_pre, f_pre = torch.randn(B, NH, S, 1), torch.randn(B, NH, S, 1) + 2.0
rec, par = mlstm_recurrent(q, k, v, i_pre, f_pre), mlstm_parallel(q, k, v, i_pre, f_pre)
print("max |recurrent - parallel| :", (rec - par).abs().max().item())

layer = MLSTMLayer(512).eval()
t = torch.randn(1, 7, 512)
t2 = t.clone(); t2[:, -1] += 1.0
with torch.no_grad():
    y1, y2 = layer(t), layer(t2)
print("earlier tokens change when the last token changes :", (y1[:, :-1] - y2[:, :-1]).abs().max().item())
print("last token changes                                :", (y1[:, -1] - y2[:, -1]).abs().max().item() > 0)
print("mLSTM layer parameters                            :", f"{n_params(layer):,}")
''')

md(r'''
The layer wraps the cell in the structure used by the released code: an up-projection into two branches, a causal depthwise convolution with SiLU, block-diagonal `q/k/v` projections,
per-head scalar gates, head-wise normalisation, a learnable skip connection, a SiLU output gate and a down-projection with dropout 0.4.

### 3.6 AECCM
AECCM is a global-context block in the style of GCNet: it pools the features into a context vector with attention weights, transforms it with two small bottleneck convolutions (1x1 and 3x3), and adds it back to its input. Its output then multiplies (gates) the output of the first mLSTM pass.
In the released code it works on the embedding after a flat reshape, and its 3x3 convolution sees a 1x1 map, so only its centre weight matters. This differs from the paper's description (section 7).
''')

code(r'''
from src.aeccm import AECCM
ae = AECCM(512)
a = ae(torch.randn(2, 7, 512))
print("AECCM output:", tuple(a.shape), "| parameters:", n_params(ae))
''')

md(r'''
### 3.7 Putting it together
The forward function is short. `m_o` is `m_out` from the diagram in section 2 and `l_o` is `LayerNorm(m_out)`; note that the second mLSTM call takes the tensor **before** LayerNorm (the `released` wiring).
The `fig1` option implements the paper's Figure 1 instead and is reserved for an ablation.
''')

code(r'''print(inspect.getsource(MLANet.forward))''')

# ----------------------------------------------------------------------------------------------- 4. data
md(r'''
## 4. Data and evaluation protocol

| Dataset | Variables | Frequency | Split (train / val / test) |
|---|---|---|---|
| ETTh1, ETTh2 | 7 | hourly | 12 / 4 / 4 months of 30 days (8,640 / 2,880 / 2,880 rows) |
| ETTm1, ETTm2 | 7 | 15 minutes | same months at 4x the rate |
| Weather | 21 | 10 minutes | 70 % / 10 % / 20 % |
| Electricity | 321 | hourly | 70 % / 10 % / 20 % |
| Traffic | 862 | hourly | 70 % / 10 % / 20 % |

**Protocol (identical for every run).**
- StandardScaler fitted on the **training rows only** (no leakage from validation or test).
- Validation and test windows start 720 rows early, so the first target step already has a full look-back. The look-back may reach into the previous split, but no target row ever does.
- Adam, loss = MAE on the standardised scale, learning rate 1e-4 (5e-4 for Electricity), the `type3` schedule from the released scripts.
- Early stopping on the **validation** MAE; the best checkpoint is reloaded and the test set is evaluated **once**.
- Seeds: 2023 primary; ETTh1 also 2024 and 2025.

*Dataset licence:* ETT is CC BY-ND 4.0 (cite the Informer paper), so it is not redistributed in this repository; `data/DATASETS.md` records provenance and SHA-256 fingerprints.
''')

code(r'''
from src.data import load_dataset, dataset_kind, split_slices

path = DATA_ETT / "ETTh1.csv"
if path.exists():
    bundle = load_dataset(DATA_ETT, "ETTh1.csv", "ETTh1", 720, 96, "OT")
    print("variables:", bundle.columns)
    print("windows  :", {k: len(v) for k, v in bundle.splits.items()}, "(look-back 720, horizon 96)")

    raw = pd.read_csv(path)
    n = len(raw)
    sl = split_slices(dataset_kind("ETTh1"), n, 720)
    train_end = sl["train"][1]
    print("scaler mean equals the TRAIN-rows mean :", np.allclose(bundle.mean, raw.iloc[:train_end, 1:].mean().values, atol=1e-6))
    print("scaler mean differs from full-data mean:", not np.allclose(bundle.mean, raw.iloc[:, 1:].mean().values, atol=1e-6))

    fig, ax = plt.subplots(figsize=(11, 3))
    ax.plot(raw["OT"].values, lw=0.5, color="0.25")
    for name, col in zip(("train", "val", "test"), ("tab:blue", "tab:orange", "tab:green")):
        s, e = sl[name]
        ax.axvspan(s, e, alpha=0.15, color=col, label=f"{name}: rows {s} to {e}")
    ax.set_title("ETTh1, target OT: the three splits (val and test slices start 720 rows early for the look-back)")
    ax.set_xlabel("row"); ax.legend(loc="upper right", fontsize=8); plt.tight_layout(); plt.show()
else:
    print("data/ETT-small/ETTh1.csv not found: skipping the data demonstration")
''')

md(r'''
### 4.1 Learning-rate schedule and early stopping
`type3` keeps the learning rate for the first three epochs and then multiplies it by 0.9 after each further epoch. Early stopping only starts counting from epoch 5 (epoch 1 for Weather),
and a tie in validation error counts as an improvement; both match the released scripts.
''')

code(r'''
from src.train import lr_at, EarlyStopping
print(inspect.getsource(lr_at))
epochs = np.arange(0, 100)
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.semilogy(epochs, [lr_at(1e-4, "type3", int(e)) for e in epochs])
ax.set_xlabel("completed epochs"); ax.set_ylabel("learning rate"); ax.set_title("type3 schedule (base 1e-4)")
plt.tight_layout(); plt.show()
''')

# ----------------------------------------------------------------------------------------------- 5. verification
md(r'''
## 5. Verification

### 5.1 Unit tests
The tests run on the CPU. They check, among other things: the hand-computed parameter counts (1,620,468 for ETTh1-96; +18,440 for 8/8), RevIN round trips, the pyramid window logic,
equivalence of the recurrent and parallel mLSTM, causality, AECCM shapes, the data splits and scaler, early stopping, the learning-rate schedule, config guards (a variant can never be labelled as the primary reproduction),
and that a resumed run reproduces an uninterrupted one exactly. The tests are forced onto the CPU because CUDA kernels are not bitwise deterministic.
''')

code(r'''
if RUN_TESTS:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider"], cwd=REPO, capture_output=True, text=True)
    print("\n".join(r.stdout.strip().splitlines()[-6:]))
    print("exit code:", r.returncode, "(0 = all passed)")
else:
    print("RUN_TESTS is False: skipped")
''')

md(r'''
### 5.2 A tiny end-to-end training run (smoke test)
Two epochs on 25 training batches of ETTh1-96 with batch size 32, on the CPU. It exists to prove that the whole pipeline works (data, model, loss, schedule, checkpoints, test evaluation, run directory),
so it is labelled `smoke_test` automatically (any run with `limits` is) and its error is **not** a result.
''')

code(r'''
from src.train import run_experiment, load_config
if RUN_SMOKE and (DATA_ETT / "ETTh1.csv").exists():
    cfg = load_config(REPO / "configs" / "etth1.yaml")
    cfg["data"]["pred_len"] = 96
    cfg["train"].update(epochs=2, batch_size=32)
    cfg["limits"] = {"max_train_batches": 25, "max_eval_batches": 20}
    cfg["tag"] = "demo"
    with tempfile.TemporaryDirectory() as tmp:
        m = run_experiment(cfg, tmp, device="cpu")
        files = sorted(p.name for p in (Path(tmp) / "ETTh1_H96_seed2023_demo").iterdir())
    print("evidence label :", m["evidence"])
    print("files written  :", files)
    print("parameters     :", f"{m['parameters']:,}")
    print("test MSE / MAE :", round(m["test_mse"], 4), "/", round(m["test_mae"], 4), "(20 eval batches only; not a result)")
else:
    print("skipped (RUN_SMOKE False or data missing)")
''')

# ----------------------------------------------------------------------------------------------- 6. results
md(r'''
## 6. Results against the paper

The full training runs were executed on Kaggle's free GPU (budget zero); this notebook only reads their `metrics.json` files from `runs/`.
Paper numbers are Table 3 of the paper (mLANet, look-back 720). "Gap" is ours minus the paper's, so a negative gap means our error is lower.
''')

code(r'''
from src.paper_results import PAPER_TABLE3, TARGET_TOLERANCE

def load_runs():
    rows = []
    for p in sorted((REPO / "runs").glob("*/metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if m["evidence"] == "smoke_test":
            continue
        rows.append(dict(dataset=m["dataset"], pred_len=m["pred_len"], seed=m["seed"], tag=m["tag"] or "-", evidence=m["evidence"],
                         mse=m["test_mse"], mae=m["test_mae"], best_epoch=m["best_epoch"], epochs_run=m["epochs_run"],
                         params=m["parameters"], device=m["device"], minutes=m["wall_seconds_this_session"] / 60,
                         peak_gb=(m["peak_cuda_mem_bytes"] or 0) / 1e9))
    return pd.DataFrame(rows)

def compare(runs, etth1_basis):
    """Primary runs against Table 3. ETTh1 uses the 3-seed mean or seed 2023; the other datasets only have seed 2023."""
    prim = runs[runs.evidence == "primary_reproduction"]
    out = []
    for ds in ("ETTh1", "ETTh2", "ETTm1", "ETTm2"):
        for h in (96, 192, 336, 720):
            g = prim[(prim.dataset == ds) & (prim.pred_len == h)]
            if ds == "ETTh1" and etth1_basis == "seed 2023":
                g = g[g.seed == 2023]
            if g.empty:
                continue
            pm, pa = PAPER_TABLE3[ds][h]
            out.append(dict(dataset=ds, H=h, runs=len(g), mse=g.mse.mean(), paper_mse=pm, mae=g.mae.mean(), paper_mae=pa))
    df = pd.DataFrame(out)
    df["gap_mse"], df["gap_mae"] = df.mse - df.paper_mse, df.mae - df.paper_mae
    df["within_0.005"] = df[["gap_mse", "gap_mae"]].abs().max(axis=1) <= TARGET_TOLERANCE
    df["config"] = df.dataset + "-" + df.H.astype(str)
    return df

runs = load_runs()
print(f"{len(runs)} finished runs: " + ", ".join(f"{k}={v}" for k, v in runs.evidence.value_counts().items()))
fmt = {"mse": "{:.4f}", "paper_mse": "{:.3f}", "gap_mse": "{:+.4f}", "mae": "{:.4f}", "paper_mae": "{:.3f}", "gap_mae": "{:+.4f}"}
''')

md(r'''
### 6.1 Every configuration
Two bases are shown because the paper does not say how many runs its numbers average. **Basis A** is the primary seed 2023 for every dataset (one run each, the same footing for all 16 cells).
**Basis B** uses the mean of seeds 2023, 2024 and 2025 for ETTh1 (the only dataset with three seeds) and seed 2023 elsewhere.
''')

code(r'''
cmpA, cmpB = compare(runs, "seed 2023"), compare(runs, "3-seed mean")
cols = ["dataset", "H", "runs", "mse", "paper_mse", "gap_mse", "mae", "paper_mae", "gap_mae", "within_0.005"]
print("BASIS A: seed 2023 for every dataset")
display(cmpA[cols].style.format(fmt).hide(axis="index"))
print("BASIS B: ETTh1 = mean of 3 seeds, other datasets seed 2023")
display(cmpB[cols].style.format(fmt).hide(axis="index"))

summary = pd.DataFrame({
    "configurations": [len(cmpA), len(cmpB)],
    "within +-0.005 (both metrics)": [int(cmpA["within_0.005"].sum()), int(cmpB["within_0.005"].sum())],
    "mean |gap| MSE": [cmpA.gap_mse.abs().mean(), cmpB.gap_mse.abs().mean()],
    "mean |gap| MAE": [cmpA.gap_mae.abs().mean(), cmpB.gap_mae.abs().mean()],
    "largest |gap|": [cmpA[["gap_mse", "gap_mae"]].abs().max().max(), cmpB[["gap_mse", "gap_mae"]].abs().max().max()],
    "mean signed gap MSE": [cmpA.gap_mse.mean(), cmpB.gap_mse.mean()],
}, index=["Basis A (seed 2023)", "Basis B (ETTh1 3-seed mean)"])
display(summary.style.format({"mean |gap| MSE": "{:.4f}", "mean |gap| MAE": "{:.4f}", "largest |gap|": "{:.4f}", "mean signed gap MSE": "{:+.4f}"}))
''')

md(r'''
**How to read the summary.** The ±0.005 target is an initial yardstick, not a pass/fail rule. The mean signed gap near zero means there is no overall bias towards being better or worse than the paper:
some datasets are better (ETTm1), others slightly worse (parts of ETTm2 and ETTh2).

### 6.2 The gaps as a picture
Green bars are inside the ±0.005 target, red bars outside; the dashed lines mark ±0.005 (Basis B).
''')

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=False)
for ax, col, name in zip(axes, ("gap_mse", "gap_mae"), ("MSE", "MAE")):
    colors = ["tab:green" if abs(g) <= TARGET_TOLERANCE else "tab:red" for g in cmpB[col]]
    ax.bar(cmpB.config, cmpB[col], color=colors)
    ax.axhline(TARGET_TOLERANCE, ls="--", color="k", lw=0.8); ax.axhline(-TARGET_TOLERANCE, ls="--", color="k", lw=0.8)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_title(f"{name} gap to the paper (ours minus paper)"); ax.tick_params(axis="x", rotation=60)
plt.tight_layout(); plt.show()
''')

md(r'''
### 6.3 Ours against the paper, by dataset
Each panel shows the error across the four horizons: ours (solid) and the paper's Table 3 (dashed).
''')

code(r'''
fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharex=True)
for j, ds in enumerate(("ETTh1", "ETTh2", "ETTm1", "ETTm2")):
    sub = cmpB[cmpB.dataset == ds]
    for i, (ours, paper, name) in enumerate((("mse", "paper_mse", "MSE"), ("mae", "paper_mae", "MAE"))):
        ax = axes[i, j]
        ax.plot(sub.H.astype(str), sub[ours], "o-", label="ours")
        ax.plot(sub.H.astype(str), sub[paper], "s--", label="paper")
        ax.set_title(f"{ds} {name}"); ax.set_xlabel("horizon")
        if i == 0 and j == 0:
            ax.legend()
plt.tight_layout(); plt.show()
''')

md(r'''
### 6.4 ETTh1 across seeds
ETTh1 is the one dataset run with three seeds. The spread tells us how much a single run can differ from the next; it is largest at horizon 720, where the mean is also furthest from the paper.
''')

code(r'''
e = runs[(runs.dataset == "ETTh1") & (runs.evidence == "primary_reproduction")]
piv = e.pivot_table(index="pred_len", columns="seed", values="mse")
piv["mean"], piv["std"] = piv.mean(axis=1), piv.std(axis=1)
piv["paper"] = [PAPER_TABLE3["ETTh1"][h][0] for h in piv.index]
print("ETTh1 test MSE by seed")
display(piv.style.format("{:.4f}"))

best = e.pivot_table(index="pred_len", columns="seed", values="best_epoch")
print("epoch chosen by early stopping (validation) - note how much it varies")
display(best)
''')

md(r'''
### 6.5 The optional 8-heads / block-size-8 experiment
The paper's Figure 2 says 8 heads and block size 8, the released scripts use 4 and 4, and the paper's parameter counts only match 8/8 (section 7.2).
We ran 8/8 as a separate `optional_experiment`. It never replaces the primary result.
''')

code(r'''
opt = runs[runs.evidence == "optional_experiment"]
if opt.empty:
    print("no optional_experiment runs found")
else:
    base = runs[(runs.dataset == "ETTh1") & (runs.evidence == "primary_reproduction") & (runs.seed == 2023)]
    both = base.merge(opt, on="pred_len", suffixes=(" 4/4", " 8/8"))[["pred_len", "params 4/4", "mse 4/4", "mae 4/4", "params 8/8", "mse 8/8", "mae 8/8"]]
    both["paper MSE"] = [PAPER_TABLE3["ETTh1"][h][0] for h in both.pred_len]
    both["paper MAE"] = [PAPER_TABLE3["ETTh1"][h][1] for h in both.pred_len]
    display(both.style.format({"mse 4/4": "{:.4f}", "mae 4/4": "{:.4f}", "mse 8/8": "{:.4f}", "mae 8/8": "{:.4f}", "params 4/4": "{:,}", "params 8/8": "{:,}"}).hide(axis="index"))
    print("One seed and the horizons run so far: the accuracy difference between 4/4 and 8/8 is too small to call.")
''')

# ----------------------------------------------------------------------------------------------- 7. analysis
md(r'''
## 7. Analysis

### 7.1 Paper versus released code
While reading the paper against its released code we found 13 places where they disagree. The primary reproduction follows the code (that is what produced the published numbers); the paper's alternatives are kept as optional ablations.
''')

code(r'''
reg = pd.DataFrame([
    ("D1", "Stacks several mLSTM layers", "One layer applied twice, shared weights", "architecture, parameter count"),
    ("D2", "mLSTM models temporal continuity", "Recurrence and causal mask over the variable axis", "meaning of the model"),
    ("D3", "AECCM captures local dependencies between time and features", "Acts on the embedding; the 3x3 convolution sees a 1x1 map", "meaning of the module"),
    ("D4", "Figure 1: second mLSTM after LayerNorm", "Second mLSTM reads the value before LayerNorm", "data flow"),
    ("D5", "Figure 2: block size 8, 8 heads", "Scripts use block size 4, 4 heads (Table 4 counts match 8/8)", "hyper-parameters"),
    ("D6", "No dropout value given", "0.4 hard-coded", "regularisation"),
    ("D7", "Script options for ratio and channels", "Ignored; values hard-coded", "hyper-parameters"),
    ("D8", "Equations (4), (6), (9), (10)", "Numerically stabilised form with extra scaling", "equations"),
    ("D9", "ETTm sampled every 5 minutes", "ETTm is 15-minute data (authors' own script comment)", "documentation error"),
    ("D10", "Electricity: 22 records per day (script comment)", "Standard file is hourly, 24 per day", "window choice"),
    ("D11", "AECCM significantly improves accuracy", "Their Table 6: the variant without it is as good or better on ETTm2", "strength of the claim"),
    ("D12", "Best on all seven datasets", "PRformer beats mLANet on Traffic and Electricity in the paper's own tables", "strength of the claim"),
    ("D13", "Table 2 baselines use look-back 96", "mLANet uses 720 (660 for Electricity)", "fairness of comparison"),
], columns=["#", "Paper says", "Released code does", "Affects"])
display(reg.style.hide(axis="index").set_properties(**{"text-align": "left"}))
''')

md(r'''
### 7.2 The parameter-count puzzle
The paper's Table 4 lists the model size per horizon. Our primary model (4 heads / block 4, as in the scripts) is consistently about 0.02 M smaller; the 8 heads / block 8 variant matches all four ETTh1 entries.
Below we *measure* both (not hand-computed) for the four ETTh1 horizons:
''')

code(r'''
paper_t4 = {96: 1.64, 192: 1.69, 336: 1.76, 720: 1.96}
rows = []
for h in (96, 192, 336, 720):
    p44 = n_params(MLANet(make_cfg(pred_len=h)))
    p88 = n_params(MLANet(make_cfg(pred_len=h, mlstm_num_heads=8, mlstm_qkv_block=8)))
    rows.append(dict(H=h, paper_M=paper_t4[h], ours_4_4_M=round(p44 / 1e6, 3), ours_8_8_M=round(p88 / 1e6, 3),
                     match_4_4=round(p44 / 1e6, 2) == paper_t4[h], match_8_8=round(p88 / 1e6, 2) == paper_t4[h],
                     extra_params_8_8=p88 - p44))
display(pd.DataFrame(rows).style.hide(axis="index"))
''')

md(r'''
**Reading.** Moving from 4/4 to 8/8 adds exactly 18,440 parameters at every horizon (gate projections +12,296 and q/k/v block weights +6,144), which is the constant offset seen against Table 4.
Hand counts on ETTh1, ETTm2 and Weather matched 12 of 12 Table 4 entries under 8/8 and none under 4/4. The most likely explanation is that the runs behind Table 4 used 8/8 while the released scripts say 4/4.
**We keep this as an open question**: we did not change the primary architecture to force a match, and we cannot confirm the explanation without the authors.

### 7.3 Cost on a free GPU
''')

code(r'''
cost = (runs[runs.evidence == "primary_reproduction"].groupby("dataset")
        .agg(runs=("mse", "size"), avg_minutes=("minutes", "mean"), max_minutes=("minutes", "max"), peak_gpu_gb=("peak_gb", "max")).round(2))
display(cost)
print("devices used:", sorted(runs.device.unique().tolist()))
''')

md(r'''
### 7.4 Main findings
1. **Close, not identical.** On ETT, about half of the 16 configurations are within ±0.005 of the paper on both metrics (exact counts in section 6.1 for each basis), and the largest single gap is about 0.01.
2. **No systematic bias.** Our errors are lower than the paper's on ETTm1 and a little higher on parts of ETTm2 and ETTh2. This looks like run-to-run and protocol variation, but we did not test that.
3. **Horizon 720 on ETTh1 is the least stable** (seed spread of about 0.027 in MSE, and early stopping picks very different epochs). A single run of the paper could land anywhere in that range.
4. **The paper and its code disagree in many places** (7.1); our parameter count supports the shared-mLSTM structure of the code and suggests the 8/8 setting behind Table 4 (7.2).
5. **The paper's superiority claim is weaker than stated** in its own tables (D11 to D13): PRformer is better on Traffic and Electricity, and the no-AECCM variant is as good on ETTm2.
''')

# ----------------------------------------------------------------------------------------------- 8. limits
md(r'''
## 8. Limits and what was not done

- **Weather, Electricity and Traffic were not run.** The data was downloaded and validated (shapes and fingerprints in `data/DATASETS.md`) and the configurations exist, but the runs were not completed.
  Memory and time for Electricity (321 variables) and Traffic (862 variables) on a free GPU are unmeasured.
- **One seed for ETTh2, ETTm1 and ETTm2.** The paper does not say how many runs its numbers average, so a single run is not a perfectly like-for-like comparison.
- **No ablations** of the model parts (independent second mLSTM, Figure 1 wiring, channel-split AECCM, intended pyramid mixing, the paper's "without AECCM" variant) and no PRformer-style control.
  The code options exist (`model.use_aeccm=false` is job set `no_aeccm`); the runs were not made.
- **No side-by-side execution of the authors' own model.** Our checks against the released code are by reading it and by hand-computed counts, not by running it.
- **Causes of the individual gaps are not identified.** They are reported, not explained.
- **GPU runs are not bitwise deterministic**, and resuming a GPU run is not bit-identical to an uninterrupted one. The unit tests therefore run on the CPU.
- **Cloud runs record `git.commit = unknown`** (the code bundle has no `.git`); each run's `config_sha256` identifies its configuration.
- **Deviation from the released training script (deliberate):** we evaluate the test set once on the best-validation checkpoint with a larger batch size; the release also evaluates test every epoch for logging, which does not affect selection.

No claim of paper-level reproduction is made for the work as a whole.
''')

# ----------------------------------------------------------------------------------------------- 9. reproduce
md(r'''
## 9. How to reproduce

### Locally (CPU)
```
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt       # use .venv/bin/python on Linux or macOS
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe scripts/check_data.py                    # validates the datasets under data/
.venv/Scripts/python.exe scripts/run.py --config configs/etth1.yaml --pred-len 96 --smoke
.venv/Scripts/python.exe scripts/aggregate.py --out docs/RESULTS_TABLE.md
```
Full training on a laptop CPU takes about 66 seconds per ETTh1 epoch, so full runs were done on a GPU.

### On Kaggle (free GPU)
1. Create two private Datasets: **mlanet-code** from `dist/mlanet-code.zip` (built by `scripts/make_cloud_bundle.py`) and **mlanet-data** containing the ETT CSV files. Do not make the data public (CC BY-ND).
2. Import `notebooks/kaggle_mlanet.ipynb` as a Notebook; add both Datasets as Inputs; set Accelerator to **GPU** and Internet to **Off**.
3. In the first cell set `JOB_SET` to one of `m7`, `etth1_all`, `ett_rest`, `h8b8_rest` or `weather`, then run all cells. The queue skips finished runs and resumes unfinished ones.
4. Download the zip produced by the last cell and unpack it into `runs/`, then re-run this notebook or `scripts/aggregate.py`.

### Presentation app
`streamlit run ui/streamlit_app.py` opens a four-page walkthrough of the paper, the idea, the results and the analysis.
''')

# ----------------------------------------------------------------------------------------------- 10. refs
md(r'''
## 10. References and file index

**References**
- J. Jiang, B. Jiang, Y. Wang, D. Miao. *mLANet: An efficient recurrent neural network for long-term time series forecasting.* Knowledge-Based Systems 325 (2025) 113971.
- M. Beck et al. *xLSTM: Extended Long Short-Term Memory.* 2024 (arXiv:2405.04517). Source of the mLSTM equations.
- Y. Yu et al. *PRformer: Pyramidal Recurrent Transformer for Multivariate Time Series Forecasting.* 2024 (arXiv:2408.10483). The baseline whose pyramidal embedding mLANet reuses; its public repository was read for the embedding design.
- T. Kim et al. *Reversible Instance Normalization for accurate time-series forecasting against distribution shift.* ICLR 2022 (RevIN).
- Y. Cao et al. *GCNet: Non-local networks meet squeeze-excitation networks and beyond.* 2019 (the global-context idea behind AECCM).
- H. Zhou et al. *Informer: Beyond efficient transformer for long sequence time-series forecasting.* AAAI 2021 (the ETT datasets; cite this when using ETT).
- H. Wu et al. *Autoformer.* NeurIPS 2021 (the benchmark collection with Weather, Electricity and Traffic).

**Documents in `docs/`**: `REPRODUCTION_ANALYSIS.md` (the pre-implementation analysis), `ARCHITECTURE.md` (specification and the discrepancy register D1 to D13),
`HYPERPARAMETER_REFERENCE.md`, `OPEN_QUESTIONS.md` (decisions log), `IMPLEMENTATION_PLAN.md` (contract and milestones), `CLOUD_RUNBOOK.md`,
`RESULTS_AND_DEVIATIONS.md` (all results and deviations) and `RESULTS_TABLE.md` (generated).
''')


def main() -> None:
    cells = []
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = REPO / "notebooks" / "mlanet_report.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, f"({len(cells)} cells)")


if __name__ == "__main__":
    main()
