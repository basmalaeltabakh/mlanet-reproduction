# mLANet — Hyper-parameter & Experimental Configuration Reference

Sources: **[P]** paper, **[R]** authors' repo (`main.py` defaults, `scripts/*.sh`, `experiments/*`, `data_provider/*`, `utils/tools.py`), **[PR]** PRformer paper/repo.
**ASSUMPTION-n** = unresolved (see `OPEN_QUESTIONS.md`). The paper itself specifies almost none of the training settings; everything below marked [R] comes only from the code.

## 1. Datasets and split boundaries

| Dataset | Rows (paper Table 1) | N | Loader | Split rule [R] | Train / Val / Test rows |
|---|---|---|---|---|---|
| ETTh1, ETTh2 | 17,420 | 7 | `Dataset_ETT_hour` | 12 / 4 / 4 months of 30 days: `[0, 8640)`, `[8640−L, 11520)`, `[11520−L, 14400)` | 8,640 / 2,880 / 2,880 |
| ETTm1, ETTm2 | 69,680 | 7 | `Dataset_ETT_minute` | same months ×4 samples/h: `[0,34560)`, `[34560−L, 46080)`, `[46080−L, 57600)` | 34,560 / 11,520 / 11,520 |
| Weather | 52,696 | 21 | `Dataset_Custom` | 70 % / 10 % / 20 %: `num_train=int(0.7n)`, `num_test=int(0.2n)`, `val=rest`; borders `[0,tr)`, `[tr−L, tr+va)`, `[n−te−L, n)` | 36,887 / 5,270 / 10,539 (hand-computed) |
| Electricity | 26,304 | 321 | `Dataset_Custom` | same | 18,412 / 2,632 / 5,260 |
| Traffic | 17,544 | 862 | `Dataset_Custom` | same | 12,280 / 1,756 / 3,508 |

- Val/test start `L` rows early so the first window's look-back lies in the preceding split (standard Informer/Autoformer protocol; no target leakage). Samples per split: `len − L − H + 1`.
- ETT files only use the first 14,400 rows (20 months) for splits; the remaining rows of ETTh (17,420) / ETTm (69,680) are unused. [R]
- Paper Table 1 lists ETTm at "5 min"; actual sampling is 15 min (authors' script comment) — documentation error in the paper.
- **Data availability**: authors point to a Google-Drive folder (README) — not retrievable by script, manual download required (ASSUMPTION-7). The PRformer repository bundles the four ETT CSVs (`dataset/ETT-small/`, Apache-2.0 repo). Weather/Electricity/Traffic come from the Autoformer/iTransformer collection (PRformer README links the same Drive file). **Checksums unknown** → verify row counts against Table 1 after download.

## 2. Input/output, features, normalisation

| Item | Paper | Repo | Proposed |
|---|---|---|---|
| Task | multivariate → multivariate | `--features M` (all columns except `date`) | same |
| Look-back L | 720 (ETT, Weather, Traffic), 660 (Electricity) [P] | same in scripts [R] | same |
| Horizons H | 96,192,336,720 [P] | same | same |
| Target column | – | `OT` (moved to last column in `Dataset_Custom`; already last in ETT) | no special handling for `M` |
| Global scaling | not described | `StandardScaler` fit on **train rows only** | same |
| Instance norm | RevIN [P] | RevIN with affine (§ARCHITECTURE 2) | same |
| Time stamps | – | computed but **unused** by the model | not used |
| Reported metric scale | – | normalised (StandardScaler) space, `inverse=False` | same |
| Missing values | – | none handled | assert none |

## 3. Model hyper-parameters (per dataset, [R] scripts)

| Setting | ETTh1 | ETTh2 | ETTm1 | ETTm2 | Weather | Electricity | Traffic |
|---|---|---|---|---|---|---|---|
| `seq_len` | 720 | 720 | 720 | 720 | 720 | **660** | 720 |
| `enc_in` (N) | 7 | 7 | 7 | 7 | 21 | 321 | 862 |
| `convWindows` | 24 48 72 144 | 24 48 72 144 | 4 16 32 96 | 4 16 32 96 | 6 24 48 144 | 22 44 66 88 132 | 24 48 72 96 144 |
| `d_model` | 512 | 512 | 512 | 512 | 512 | 512 | **880** |
| `context_length` | 512 | 512 | 512 | 512 | 512 | 512 | **880** |
| `num_heads` (mLSTM) | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| `qkv_proj_blocksize` | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| `conv1d_kernel_size` | 8 | 8 | 8 | 8 | 8 | 8 | 8 |
| `proj_factor` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| `bias` | True | … | … | … | … | … | … |
| AECCM `inplanes` / `ratio` | **8 / 0.5 (hard-coded; CLI 8 / 0.25 ignored)** | | | | | | |
| `rnnMixTemperature` τ | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 |
| PRE `conv_channels` | 128 (hard-coded) | | | | | | |
| `label_len` | 48 (unused by the model) | | | | | | |

## 4. Optimisation [R] (paper gives none of these)

| Setting | ETTh1 | ETTh2 | ETTm1/m2 | Weather | Electricity | Traffic |
|---|---|---|---|---|---|---|
| Optimiser | Adam, no weight-decay, default betas | | | | | |
| Initial LR | 1e-4 | 1e-4 | 1e-4 | 1e-4 | **5e-4** | 1e-4 |
| Batch size (train) | 256 | 256 | 256 | 64 | 16 | 16 |
| Max epochs | **300** | 200 | 200 | 200 | 100 | 200 |
| Early-stopping patience | 50 | 30 | 30 | 30 | 50 | 30 |
| Loss | MAE (`--loss mae`) | | | | | |
| LR schedule `type3` | constant until epoch 2, then `lr = lr0·0.9^(e−3)` for `e ≥ 3` where `e` is the number of completed epochs | | | | | |
| AMP | off | | | | | |
| Gradient clipping | none | | | | | |
| Dropout | 0.4 (mLSTM, ×2 uses) + 0.4 (final); PRE dropout unused | | | | | |
| `num_workers` | 10 (Windows: use 0) | | | | | |
| Random seed | `2023` for `random`, `numpy`, `torch` (`torch.manual_seed` also seeds CUDA); cuDNN determinism **not** enabled | | | | | |
| Repeats (`--itr`) | 1 — paper reports **single runs, no variance** | | | | | |

### Early stopping / checkpoint selection [R]
- Validation loss = MAE on the val split (same criterion as training), batch size = train batch size, `drop_last=True`.
- `EarlyStopping` is only *called* when `epoch > 3` (0-indexed) **or** the dataset path contains `weather` → no checkpoint exists for epochs 1–4 on other datasets (the code crashes on `load_state_dict` if training ends earlier).
- Best-val checkpoint is reloaded after training and evaluated once on test with **batch size 1**, `drop_last=True`, no shuffling.
- The test split is also evaluated **every epoch** for logging only; it is not used for selection (no leakage), but it is expensive (ETTm: ~11 k single-sample forward passes per epoch).
- Metrics: MSE/MAE over the whole `(samples×H×N)` array in standardised space.

## 5. Paper configuration vs proposed implementation

| Aspect | Paper | Authors' repo | **Proposed implementation** | Status |
|---|---|---|---|---|
| Framework | PyTorch, RTX 4090 24 GB [P] | PyTorch 2.5.1+cu121, Python 3.10 | PyTorch, device-agnostic | ASSUMPTION-6 (local HW has no CUDA GPU) |
| Datasets | 7 public sets [P] | Drive link | same, manual download + row-count checks | ASSUMPTION-7 |
| Look-back | 720 / 660 | same | same | confirmed |
| Horizons | 96–720 | same | same | confirmed |
| Splits | not stated | ETT 12/4/4 mo; others 7/1/2 | same | confirmed [R] |
| Scaling | RevIN [P] | StandardScaler + RevIN | same | confirmed [R] |
| mLSTM depth | "stacked layers" / two-layer [P] | 1 shared instance used twice | **Default: shared single instance (matches Table 4 params)**; config flag for an independent 2nd layer as an ablation | ASSUMPTION-1 |
| mLSTM axis | temporal causality [P] | variate axis | follow code | ASSUMPTION-2 |
| AECCM reshape | `(B,C,N,L/C)` [P] | flat reshape on embedding | follow code; optional "semantic" variant as ablation | ASSUMPTION-3 |
| Dropout | not stated | 0.4 / 0.4 | 0.4 / 0.4 | ASSUMPTION-5 |
| Optimiser, LR, batch, epochs, patience | not stated | table in §4 | as §4 | taken from [R] only |
| LR schedule | not stated | `type3` | `type3` | [R] |
| Loss | MAE [P] | MAE | MAE | confirmed |
| Seeds / repeats | not stated | 2023, 1 run | **approved:** primary seed 2023; ETTh1 repeated with 2024 and 2025; mean ± std once all three exist; each run stored separately | decided |
| Acceptance | – | – | **approved:** ±0.005 MSE/MAE vs paper is an *initial target*, not unconditional pass/fail; larger gaps investigated and documented | decided |
| mLSTM heads / block | Fig. 2: 8 / 8 | scripts 4 / 4 | primary 4 / 4; extra ETTh1-96 run with 8 / 8 (H-17) | decided (primary), run pending approval Q-B6 |
| Test protocol | not stated | bs=1, drop_last | same metrics, larger eval batch; test only after training (val-selected checkpoint) | proposed, documented deviation |
| Mixed precision | – | off | off | – |

## 6. Reported results used as targets (paper Table 3, look-back 720) [P]

MSE / MAE (mLANet): ETTh1 `0.350/0.380, 0.392/0.407, 0.424/0.428, 0.446/0.464`; ETTh2 `0.266/0.325, 0.333/0.371, 0.363/0.396, 0.392/0.427`; ETTm1 `0.280/0.331, 0.321/0.357, 0.354/0.378, 0.411/0.409`; ETTm2 `0.154/0.239, 0.210/0.280, 0.272/0.321, 0.352/0.375`.
Table 2 adds Weather `0.139/0.179, 0.185/0.224, 0.235/0.266, 0.304/0.316`, Electricity `0.130/0.224, 0.153/0.244, 0.166/0.259, 0.190/0.282`, Traffic `0.367/0.245, 0.392/0.257, 0.408/0.265, 0.448/0.285`.
Internal inconsistencies between tables (≤ 0.001, e.g. ETTh1-336 MSE 0.424 in Tables 2/3/5/6 vs 0.425 in Table 4; ETTh1-720 MAE 0.464 vs 0.465; Weather-720 MAE 0.316 vs 0.317) imply different runs/rounding → a realistic acceptance tolerance is **±0.005 MSE/MAE** on the standardised scale, to be agreed (Q).
Strongest like-for-like comparator: **PRformer** (same PRE, same look-back; ETTh1-96 0.354/0.383). mLANet's margin over it is small (≈0.002–0.01 on ETT/Weather) and reversed on Electricity and Traffic.

## 7. Compute estimates (ASSUMPTION-6; none measured by us)

Paper Table 4 (RTX 4090): ETTh1 bs256 ≈ 1.6 GB, 1.0 s/epoch; ETTm2 bs256 ≈ 9.8 GB, 6.8 s/epoch; Weather bs64 ≈ 5.1 GB, 24–46 s/epoch.
Electricity (bs16, 321 tokens, 660 steps) and Traffic (bs16, 862 tokens, D=880) are not reported; our analytic guess is a few GB to ~10 GB (mLSTM parallel form materialises several `(B,NH,N,N)` float32 matrices — ~190 MB each for Traffic — and PRE processes `B·N ≈ 13.8 k` univariate sequences).
Local machine: AMD integrated graphics (no CUDA), 15 GB RAM, 84 GB free disk. → CPU for unit tests/smoke runs; real training needs a CUDA GPU (cloud/Colab/Kaggle) or very long CPU runs (ETTh1 is the only feasible CPU target).
