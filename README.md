# mLANet reproduction (PyTorch)

Independent PyTorch re-implementation of **mLANet: An efficient recurrent neural network for long-term time series forecasting**
(Jiang, Jiang, Wang, Miao; *Knowledge-Based Systems* 325 (2025) 113971), with an honest comparison against the paper.

The code is written independently from the paper's maths and the xLSTM paper. The authors' released repository was read as a specification of
behaviour where the paper and the code disagree (13 documented discrepancies, `docs/ARCHITECTURE.md` section 10). It is never called "paper-faithful" where they differ.

## Results in one paragraph
On the four ETT datasets × four horizons (look-back 720, standardised scale), 8 of 16 configurations are within ±0.005 of the paper's Table 3 on both metrics
using a single seed (2023); 9 of 16 when ETTh1 uses its 3-seed mean. Mean |Δ MSE| is 0.0047 and the largest gap is 0.0098. ETTh1 at H = 720 is the weakest (3-seed mean +0.0136 MSE).
Weather, Electricity, Traffic, ablations and the oracle comparison with the authors' code were **not** run. No paper-level reproduction is claimed.
Details, per-seed values and deviations: `docs/RESULTS_AND_DEVIATIONS.md`; generated table: `docs/RESULTS_TABLE.md`.

## Presentation app
Live: **https://mlanet.streamlit.app/**

`streamlit run ui/streamlit_app.py` (after `pip install -r requirements-app.txt`) opens a four-page walkthrough: the paper and its venue, the model idea,
our results against the paper's Table 3, and the analysis. It reads `runs/*/metrics.json`; no data or checkpoints are needed.

### Deploying the app (Streamlit Community Cloud)
1. Push the repository to GitHub (the app reads only `runs/*/metrics.json` and `runs/*/log.csv`, which are committed; no data or checkpoints are needed).
2. On [share.streamlit.io](https://share.streamlit.io) choose *New app*, pick this repository and branch `main`, and set **Main file path** to `ui/streamlit_app.py`.
3. Dependencies come from `ui/requirements.txt` (streamlit, pandas, numpy; no torch). A private repository can be deployed if you authorise Streamlit to read it; check the current free-tier limits.

## Layout
| Path | Content |
|---|---|
| `src/` | `revin.py`, `embedding.py` (pyramidal RNN embedding), `mlstm.py`, `aeccm.py`, `model.py`, `data.py`, `train.py`, `metrics.py`, `paper_results.py` |
| `configs/` | one YAML per dataset, hyperparameters from the released scripts |
| `scripts/` | `run.py` (single run), `run_queue.py` (resumable job sets), `aggregate.py`, `check_data.py`, Kaggle notebook/bundle builders |
| `tests/` | 141 CPU tests (shapes, maths of the mLSTM, data protocol, resume, queue) |
| `runs/` | per-run `config.yaml`, `log.csv`, `metrics.json` (checkpoints are git-ignored) |
| `ui/` | Streamlit presentation app |
| `notebooks/mlanet_report.ipynb` | explained, executed report notebook (start here) |
| `docs/` | analysis, architecture, hyperparameters, decisions, plan, runbook, results |
| `data/DATASETS.md` | provenance, licence and SHA-256 of datasets (the data itself is not committed) |

## Setup and use
```
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt     # Windows; use .venv/bin/python on Linux/macOS
.venv/Scripts/python.exe -m pytest -q                           # 141 tests, CPU
.venv/Scripts/python.exe scripts/check_data.py                  # needs the datasets under data/ (see data/DATASETS.md)
.venv/Scripts/python.exe scripts/run.py --config configs/etth1.yaml --pred-len 96 --smoke    # tiny run, labelled smoke_test
.venv/Scripts/python.exe scripts/aggregate.py --out docs/RESULTS_TABLE.md
```
Full training was done on Kaggle's free GPU (`notebooks/kaggle_mlanet.ipynb`, `docs/CLOUD_RUNBOOK.md`). A full ETTh1 run takes minutes on a GPU and about 66 s per epoch on a laptop CPU.

## Protocol (same for every run)
Adam, MAE loss on standardised data, learning-rate schedule `type3`, early stopping on validation MAE, scaler fitted on training rows only,
test evaluated once on the best-validation checkpoint. Seeds: 2023 primary; ETTh1 also 2024 and 2025. Test data was never used to choose a checkpoint, seed or hyperparameter.
Every result carries an evidence label in `metrics.json`: `primary_reproduction`, `optional_experiment` (e.g. 8 heads / block 8) or `smoke_test`.

## Known open points
- Parameter count: 1.620M (4 heads / block 4, hand count and measured) vs 1.64M in the paper. The variant with 8 heads / block 8 has 1,638,908 parameters and matches, but it did not change accuracy measurably (ETTh1-96, one seed). Unresolved; 4/4 stays primary.
- The released model's pyramidal-embedding mixing weights are constant 1 (softmax over a singleton axis); this is reproduced as released and documented.
- GPU runs are not bitwise deterministic; resuming a GPU run is not bit-identical to an uninterrupted one.

## Data and licence
ETT data: CC BY-ND 4.0 (cite Zhou et al., Informer, AAAI 2021); not redistributed here. See `data/DATASETS.md`.
