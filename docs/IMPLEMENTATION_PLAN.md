# mLANet — Final Architecture Contract and Implementation Plan

Status: **approved; implementation in progress (M1–M5 done, see section 10).** Read together with `ARCHITECTURE.md` (§0 taxonomy), `HYPERPARAMETER_REFERENCE.md`, `OPEN_QUESTIONS.md`.

Terminology: **Primary** = our independent reproduction of the *released code's behaviour* (never described as paper-faithful where they disagree). **Alt A1–A4** = optional ablations.

## 1. Principles
1. Independence: written from the xLSTM paper (Eqs. 18–27, 71–86), the PRformer paper, and the *behavioural* description in `ARCHITECTURE.md`. The authors' files are not copied or translated line by line.
2. Every non-primary behaviour is behind an explicit config flag; defaults = primary.
3. Numbers in docs marked "hand-computed" become exact unit-test assertions; a failing test is a finding to document, not a number to tweak.
4. No leakage: scaler fit on training rows only; checkpoint chosen on validation; test touched once per run.
5. Deviations from the released protocol are listed (§9).

## 2. Final primary architecture (contract)

```
x (B,L,N) → RevIN(N, eps=1e-5, affine) → PRE(windows, D, τ) → x_e (B,N,D)
a   = AECCM(x_e; C=8, ratio=0.5, mode=flat_reshape)            (B,N,D)
m1  = mLSTM(x_e)                       # one module, shared
m_o = m1 * a + x_e
l_o = LayerNorm(D)(m_o)
m2  = mLSTM(m_o)                       # SAME module (wiring="released")
out = Dropout(0.4)(l_o + m2 + x_e)
y   = Linear(D→H)(out) → (B,H,N) → RevIN⁻¹ → (B,H,N)
```
- PRE: conv pyramid (128 channels, no activation/dropout) + GRU final states + top-down nearest-upsample fusion + softmax(rate/τ) mixing + `Linear(width→D)`; chain partition per `ARCHITECTURE.md §3.1`; the output width is **computed**, not hard-coded.
- mLSTM layer: `proj_up(D→2I)`, depthwise causal conv k=8 over the token axis, SiLU, block-diagonal q/k/v, per-head scalar gates from `[q;k;v]` (forget bias init linspace(3,6), input bias N(0,0.1), zero weights), parallel stabilised cell (xLSTM Eqs. 79–86), head-wise GroupNorm (weight 1+w, no bias), learnable skip, SiLU(z) gate, `proj_down`, dropout 0.4; `I = ceil(proj_factor·D/64)·64`; heads/block default 4/4.
- Mask: boolean lower-triangular over the N variate tokens, built on the fly (no fixed `context_length` buffer; `context_length` accepted in configs for compatibility and checked `≥ N`).

## 3. Repository layout (maps onto the existing scaffold)

```
src/revin.py      RevIN
src/embedding.py  split_windows(), PyramidalRNNEmbedding
src/mlstm.py      mlstm_recurrent(), mlstm_parallel(), MLSTMCell, MLSTMLayer
src/aeccm.py      AECCM (modes: flat_reshape | channel_split)
src/model.py      MLANet (variants via config)
src/data.py      ETT / custom datasets, split borders, scaler, DataLoaders
src/metrics.py    mse, mae
src/train.py      train / validate / test / early stopping / run-directory writer
configs/*.yaml    one per dataset + variants (etth1.yaml first)
tests/            pytest suite (§5)
scripts/          check_data.py, run.py, aggregate.py, make_fixtures.py (oracle, §6)
data/             git-ignored; data/DATASETS.md is the one tracked file (needs a .gitignore exception)
runs/<ds>_H<h>_seed<s>/{config.yaml,log.csv,metrics.json,best.pt}   best.pt git-ignored
results/metrics/  aggregated JSON/CSV (tracked, small)
```
`app/` (Streamlit placeholders) untouched.

## 4. Config contract (YAML, all keys validated at load)

```yaml
data:   {name: ETTh1, root: data/ETT-small, file: ETTh1.csv, features: M, seq_len: 720, pred_len: 96, target: OT}
model:
  d_model: 512
  conv_windows: [24, 48, 72, 144]
  rnn_mix_temperature: 0.002
  pre_conv_channels: 128
  pre_mix_mode: released                             # A5: intended
  mlstm: {num_heads: 4, qkv_block: 4, conv_kernel: 8, proj_factor: 1.0, bias: true, dropout: 0.4,
          share_weights: true}                       # A1: false;  A4: num_heads: 8, qkv_block: 8
  aeccm: {mode: flat_reshape, inplanes: 8, ratio: 0.5}   # A3: channel_split
  wiring: released                                   # A2: fig1
  final_dropout: 0.4
train:  {optimizer: adam, lr: 1.0e-4, lr_schedule: type3, batch_size: 256, epochs: 300, patience: 50,
         early_stop_start_epoch: 5, loss: mae, seed: 2023, num_workers: 0, amp: false}
eval:   {batch_size: 256}
```
Per-dataset values from `HYPERPARAMETER_REFERENCE.md §3–4`. Unknown keys raise an error.

## 5. Test plan (CPU, pytest) with exact targets

| Test | Assertion |
|---|---|
| `split_windows` | `[24,48,72,144]→[[24,72,144],[24,48]]`; `[6,24,48,144]→[[6,24,48,144]]`; `[4,16,32,96]→[[4,16,32,96]]`; `[22,44,66,88,132]→[[22,66,132],[22,44,88]]`; `[24,48,72,96,144]→[[24,72,144],[24,48,96]]` (hand-derived; mismatches are findings) |
| PRE widths | per-window hidR as in `ARCHITECTURE.md §3.2`; concat width 512 / 510 / 880; output `(B,N,D)` |
| PRE shapes | ETTh1 stage lengths 30,10,5 / 30,15; ETTm 180,45,22,7 incl. pad branch |
| RevIN | `inverse(forward(x)) == x` to 1e-5; per-variate mean≈0, var≈1 over time at init |
| mLSTM math | recurrent (xLSTM Eqs. 19–27, stabilised) vs parallel (Eqs. 79–86) agree to 1e-4 (fp32) on random data and with large gate pre-activations (no NaN/Inf) |
| mLSTM structure | causal over tokens: perturbing token j changes outputs only for tokens ≥ j; `I=896` for D=880; param count of one layer = 813,576 (D=512, 4/4) |
| Shared module | model with `share_weights=true` has one mLSTM parameter set; `false` doubles it |
| AECCM | parameter count 761 (ratio 0.5); output = `x + broadcast(context)`; `flat_reshape` reproduces the documented index mapping; `channel_split` differs |
| Full model | ETTh1 H=96 params **1,620,468**; 8/8 → **1,638,908**; ETTm2 H=96 (windows 4 16 32 96) **1,672,051**; Weather H=96 **1,672,335**; output shape `(B,H,N)`; backward gives finite grads for every parameter |
| Data splits | ETTh1 L=720,H=96: train windows 7825, val 2785, test 2785; row counts per `HYPERPARAMETER_REFERENCE.md §1`; **no window in val/test contains a target row from an earlier split except the look-back overlap**; scaler stats equal train-only stats |
| Determinism | same seed + CPU → identical first-step loss |
| LR schedule / early stopping | unit tests reproducing `type3` values and the epoch-5 start rule |

If a hand-derived target is wrong, the test fails and the doc is corrected with the reason recorded; targets are never edited just to pass.

## 6. Validation against the released code (Q5) — APPROVED under strict isolation (runs at M6, not before)

Approved conditions: scratch environment, CPU only, fixed random inputs/seeds, model inference only; inspect entry point and dependencies first; no training scripts or unrelated code; network disabled during execution if possible; outputs saved as fixtures. **If safe isolation cannot be guaranteed, fall back to static validation only** and say so. Evidence label for everything produced here: *runtime validation*; everything derived without running: *static analysis*.

Goal: compare *behaviour*, not source. With permission, a single script (`scripts/make_fixtures.py`) will, inside an isolated scratch venv on CPU, import only the authors' `model/mLAN.py` + `layers/`, build the models for ETTh1/ETTm2/Weather configs, and save: parameter counts, per-module output shapes, and outputs for fixed random inputs, plus the state dict as `.npy`/`.pt` fixtures. Our tests then:
1. check parameter/shape equality;
2. **load the authors' weights into our model** (name mapping documented) and require output agreement ≈1e-4 for variate-axis recurrence, matrix-memory update, stabilisation, gate calculation, shared-module use;
3. record any differing behaviour in a table "maths vs released vs ours".

Without permission: only static equivalence arguments plus the recurrent/parallel self-consistency tests; the report will say validation was static.

## 7. Compute plan
- **Local CPU** (15 GB RAM): all unit tests; **smoke test** = ETTh1, H=96, L=720, seed 2023, batch 32, ≤ 50 optimiser steps on a train subset + one validation pass on a subset; asserts finite loss, decreasing loss trend, correct shapes, run directory written. Time per epoch measured and recorded to decide whether a full ETTh1-96 run is feasible on CPU (Table 4 reports ~1 s/epoch on an RTX 4090; CPU cost unknown).
- **Cloud NVIDIA GPU, budget $0** (decided): Kaggle free GPU first, Google Colab free as fallback — see `docs/CLOUD_RUNBOOK.md` (written in M1). Runs must be resumable (`last.pt` each epoch, `--resume`) because free sessions are time-limited. Full ETTh1 (4 horizons × 3 seeds), ETTh2, ETTm1/2, Weather, then Electricity and Traffic. Nothing is rented or paid for.
- **Evidence labels** in every `metrics.json`/report: `static_analysis`, `runtime_validation`, `primary_reproduction`, `optional_experiment`. The 8/8 ETTh1-96 run is `optional_experiment` and never replaces the 4/4 primary.
- Expected memory (not measured): from Table 4 ≈ 1.6 GB (ETTh1, bs 256), 9.8 GB (ETTm2, bs 256), 5.1 GB (Weather, bs 64); Electricity/Traffic to be measured at M9 with bs 16.

## 8. Experiment protocol and storage
1. Order: ETTh1-96 (smoke → full) → ETTh1 all H → seeds 2024/2025 for ETTh1 → ETTh2, ETTm1, ETTm2, Weather → Electricity, Traffic.
2. Each run: `runs/<dataset>_H<h>_seed<s>/` with the resolved config, per-epoch log (train/val MAE, lr, time), final test MSE/MAE (best-val checkpoint), git commit hash, torch/Python versions, wall time, peak memory.
3. `scripts/aggregate.py` → mean ± std across the three seeds (ETTh1) and a comparison table vs paper Tables 2/3/4 with Δ and a column flagging |Δ| > 0.005.
4. Any |Δ| > 0.005 gets an entry in `docs/RESULTS_AND_DEVIATIONS.md` with hypotheses tested (heads 8/8, protocol difference, seed variance, etc.), never silent tuning. We do **not** tune hyper-parameters on test data.
5. Ablations after the primary is done: A4 (8/8) first (ETTh1-96), then A1, A2, A3, A5 (intended PRE mixing), mLSTM-free ablation (Table 6 analogue), and — only if you say go — the PRformer-style control.

## 9. Documented deviations from the released training protocol
- Test evaluated **once** after training (released code evaluates test each epoch for logging only; selection unaffected) — evaluation batch size > 1 (metrics identical when all samples are used).
- `num_workers=0` (Windows), CPU/GPU-agnostic device handling, no hard-coded mask buffer.
- Seeds: 2023 primary as in the release; 2024/2025 added; cuDNN determinism requested where possible, GPU bit-reproducibility not guaranteed.
- Everything else (Adam, MAE loss, `type3` schedule, early stopping from epoch 5, drop_last on train/val, standardised-space metrics) follows the release.

## 10. Milestones and exit criteria

| # | Milestone | Exit criterion |
|---|---|---|
| M0 | This plan approved | your approval + answers to OPEN_QUESTIONS B1–B6 |
| M1 | Environment + data — **DONE (file inspection / static arithmetic)** | pinned requirements, `pytest` runs (12 passed), ETT CSVs in `data/` (git-ignored), `data/DATASETS.md`, `scripts/check_data.py` OK for 4 ETT files; Weather/Electricity/Traffic MISSING until manually downloaded; `docs/CLOUD_RUNBOOK.md` written |
| M2 | RevIN, windows, PRE — **DONE (unit tests of our implementation; hand-derived targets met)** | `src/revin.py`, `src/embedding.py`, 39 tests green; PRE params 755,845 / 807,428 / 807,684 match hand counts; found inert `rateParameter` mixing in the release (see `ARCHITECTURE.md §3.4`) |
| M3 | mLSTM — **DONE (unit tests of our implementation against xLSTM maths)** | `src/mlstm.py`; recurrent ≡ parallel ≡ unstabilised explicit matrix-memory oracle (float64, 1e-9); finite for gate pre-activations ~N(0,30²) in fp32; causal over the token axis; layer params 813,576 (4/4), 832,016 (8/8), 2,412,920 (E=880, inner 896) — all equal the hand counts; 72 tests green |
| M4 | AECCM + full model — **DONE (unit tests of our implementation)** | `src/aeccm.py`, `src/model.py` (`ModelConfig` with flags for A1–A5); ETTh1 params 1,620,468 / 1,669,716 / 1,743,588 / 1,940,580, 8/8 variant 1,638,908 …; ETTm2-96 1,672,051; Weather-96 1,672,335; AECCM 761 — all equal the hand counts. Table 4 rounded values: 8/8 matches 12/12, 4/4 0/12 (H-17 stays unresolved; primary stays 4/4). RevIN affine-equivariance, shapes for Electricity/Traffic, finite grads, shared-module gradient accumulation tested |
| M5 | Data + trainer + smoke — **DONE (unit tests + one `smoke_test` run; not a reproduction result)** | `src/data.py`, `src/metrics.py`, `src/train.py`, `scripts/run.py`, 7 dataset configs; 136 tests green (resume reproduces an uninterrupted run exactly; no split leakage; evidence-label guards). Smoke run `runs/ETTh1_H96_seed2023_smoke` (batch 32, 2 epochs, 25 train / 20 eval batches, CPU): params 1,620,468 on the real data, train MAE 0.580→0.528, **0.27 s per train step at batch 32**, i.e. ≈ 66 s for a full training epoch (7,825 windows) on this CPU. Its test MSE/MAE (0.394/0.417) come from a 20-batch subset after 50 steps and carry no information about reproduction |
| M6 | Oracle validation (if authorised) | weight-loading agreement table complete |
| M7 | ETTh1-96, seed 2023 | **DONE (Kaggle GPU)**: primary 0.3557/0.3813 (Δ +0.0057/+0.0013), 8/8 optional 0.3554/0.3810; see docs/RESULTS_AND_DEVIATIONS.md |
| M8 | ETTh1 all H × 3 seeds | **DONE (Kaggle GPU)**: mean ± std in docs/RESULTS_AND_DEVIATIONS.md; H=96/192/336 within ±0.005, H=720 not |
| M9 | other datasets | **PARTIAL**: ETTh2, ETTm1, ETTm2 done (seed 2023); Weather prepared; Electricity and Traffic not run |
| M10 | Ablations A1–A4 (+ optional control) | ablation table |
| M11 | Final report | reproduction report with all discrepancy entries |

## 11. Risks to the plan
- Hand-derived targets may be wrong (mitigation: oracle fixtures, §6).
- CPU time for ETTh1 may be too long for 3 seeds × 4 horizons → cloud.
- Table 3 may not be reproducible with the scripts' 4/4 setting if H-17 is true (the paper's tables may come from 8/8 runs); we report both on ETTh1-96 and discuss.
- Data files from Drive may differ from the versions used by the authors (row counts checked).
