# Datasets — provenance, preprocessing, split protocol

The CSV files under `data/` are **not committed** (see `.gitignore`; only this file is tracked). Check them with `python scripts/check_data.py`.

Labels used in this repository for evidence: **static analysis** (read from code/papers), **runtime validation** (observed by running something), **primary reproduction**, **optional experiment**. Everything in this file is *static analysis* or *file inspection* unless stated.

## 1. Provenance and licence

| Dataset | Expected path | Source | Licence / attribution | Status |
|---|---|---|---|---|
| ETTh1, ETTh2, ETTm1, ETTm2 | `data/ETT-small/ETT{h1,h2,m1,m2}.csv` | Electricity Transformer Dataset, `https://github.com/zhouhaoyi/ETDataset` (folder `ETT-small`), downloaded directly from the original repository | The dataset repository's `LICENSE` file is *Creative Commons Attribution-NoDerivatives 4.0 International (CC BY-ND 4.0)*; GitHub's licence detector reports "Other/NOASSERTION", so the licence text itself was read. Attribution required: cite Zhou et al., *Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting*, AAAI 2021, pp. 11106–11115. **NoDerivatives:** we use the files unmodified (all normalisation happens in memory at load time) and do not redistribute them. | present, verified |
| Weather | `data/weather/weather.csv` | Autoformer / Time-Series-Library benchmark collection (Wu et al., NeurIPS 2021), Google-Drive archive linked from the authors' README and from the iTransformer/PRformer READMEs | licence of the archive not stated in the sources we read — **to be recorded by whoever downloads it** | present, check_data OK; sha256 `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63` (downloaded 2026-12 by the user; licence terms still to be recorded) |
| Electricity | `data/electricity/electricity.csv` | same archive (original data: UCI ElectricityLoadDiagrams20112014) | as above; UCI data has its own terms — record on download | present, check_data OK; sha256 `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad` (downloaded 2026-12 by the user; licence terms still to be recorded) |
| Traffic | `data/traffic/traffic.csv` | same archive (original data: California DOT PeMS) | as above — record on download | present, check_data OK; sha256 `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16` (downloaded 2026-12 by the user; licence terms still to be recorded) |

The ETT copy in the PRformer repository (Apache-2.0 for *code*) is byte-identical to the original (SHA-256 compared); we nevertheless took the files from the original source because the code licence does not govern the data.

## 2. File fingerprints (ETT, as downloaded 2026-12-06)

| File | Rows (excl. header) | Columns | SHA-256 |
|---|---|---|---|
| ETTh1.csv | 17,420 | date,HUFL,HULL,MUFL,MULL,LUFL,LULL,OT | `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066` |
| ETTh2.csv | 17,420 | same | `a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b` |
| ETTm1.csv | 69,680 | same | `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e` |
| ETTm2.csv | 69,680 | same | `db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd` |

Row counts equal paper Table 1 (17,420 / 69,680). Note: the paper lists ETTm at 5-minute frequency; the files are 15-minute (verified by `check_data.py`).

Expected shapes for the manual downloads (from paper Table 1 and the benchmark): Weather 52,696 × 22 (incl. `date`), Electricity 26,304 × 322, Traffic 17,544 × 863. `OT` must be the last column; `check_data.py` fails otherwise (the released model is causal over variate order, so column order matters).

## 3. Preprocessing (primary reproduction = released-code behaviour)

1. Read CSV; drop `date`; keep all remaining columns in file order (`features = M`). Timestamps are not used by the model.
2. `StandardScaler` (mean, population std, per column) **fitted on the training rows only**, applied to all rows.
3. RevIN inside the model (per-sample, per-variate over the look-back window).
4. Metrics are computed on the standardised scale (no inverse transform), as in the released protocol.

## 4. Split protocol (verified from the released data loader)

`L` = look-back, `H` = horizon. Validation and test slices start `L` rows early so the first window's look-back lies in the previous split; **targets never come from an earlier split's future**: a window starting at row `s` uses rows `s..s+L−1` as input and `s+L..s+L+H−1` as target, and every target row lies inside the slice of its own split.

| Dataset | Train rows | Val slice | Test slice |
|---|---|---|---|
| ETTh1/2 | `[0, 8640)` | `[8640−L, 11520)` | `[11520−L, 14400)` |
| ETTm1/2 | `[0, 34560)` | `[34560−L, 46080)` | `[46080−L, 57600)` |
| Weather / Electricity / Traffic | `[0, ⌊0.7n⌋)` | `[⌊0.7n⌋−L, ⌊0.7n⌋+val)` | `[n−⌊0.2n⌋−L, n)` with `val = n−⌊0.7n⌋−⌊0.2n⌋` |

Windows per split = `len(slice) − L − H + 1`. For ETTh1, L=720, H=96: train 7,825, val 2,785, test 2,785 (checked by `check_data.py`). ETT rows beyond 14,400 (h) / 57,600 (m) are never used.

Custom-dataset sizes (hand-computed): Weather train 36,887 / val 5,270 / test 10,539; Electricity 18,412 / 2,632 / 5,260; Traffic 12,280 / 1,756 / 3,508.

## 5. Manual download instructions (Weather, Electricity, Traffic)

1. Open the Google-Drive archive linked in the authors' README (`https://drive.google.com/drive/folders/1-DuJrjlhPwfwx8JHPo_qsHPozVEhGpDc`) or the iTransformer archive linked in PRformer's README (`https://drive.google.com/file/d/1l51QsKvQPcqILT3DwfjCgx8Dsg2rpjot/view`).
2. Place files as in the table in §1.
3. Run `python scripts/check_data.py` and append the reported SHA-256 and the licence/terms you found to the table in §1.
