# Code walkthrough and expected questions

A guide to the codebase for the practical exam: where each idea lives, how data moves through the code, and the questions you are most likely to be asked, with answers.
Everything here describes the code as it is in this repository; file and function names are real.

## 1. The big picture in one minute

We re-implemented the mLANet forecasting model in PyTorch, independently of the authors' code, trained it on the four ETT datasets on a free Kaggle GPU, and compared our test errors with the paper's Table 3.
Where the paper and the authors' released code disagree, the primary reproduction follows the released code (that is what produced the published numbers), and the paper's alternatives are optional ablations.

```
python scripts/run.py --config configs/etth1.yaml --pred-len 96
        |
        v
src/train.py: run_experiment(cfg)
   |-- src/data.py     load_dataset()      CSV -> scaler (train rows only) -> windows (B, 720, N) and (B, H, N)
   |-- src/model.py    MLANet(cfg)         the network
   |       |-- src/revin.py       RevIN              normalise / de-normalise each variable
   |       |-- src/embedding.py   PyramidalRNNEmbedding   (B, 720, N) -> (B, N, 512)
   |       |-- src/aeccm.py       AECCM               global-context gate
   |       `-- src/mlstm.py       MLSTMLayer          matrix-memory recurrence over the N tokens
   |-- training loop: Adam, MAE loss, type3 learning-rate schedule, early stopping on validation MAE
   `-- reload best-validation checkpoint -> evaluate test ONCE -> runs/<name>/metrics.json
```

## 2. File map

| File | Lines | What to say about it |
|---|---|---|
| `src/model.py` | 101 | `ModelConfig` (all hyper-parameters, one dataclass) and `MLANet`. The forward pass is about 15 lines; read it first. |
| `src/revin.py` | 59 | Reversible instance normalisation. `normalize` returns the normalised tensor and the statistics; `denormalize` undoes it on the forecast. |
| `src/embedding.py` | 166 | Pyramidal RNN embedding: `split_windows` (chains of window sizes), `gru_widths`, and the module that runs strided convolutions, then a GRU on each map, merging coarse to fine. |
| `src/mlstm.py` | 214 | `mlstm_recurrent` and `mlstm_parallel` (the cell maths), `BlockDiagLinear`, `CausalDepthwiseConv1d`, `HeadwiseLayerNorm`, `MLSTMCell`, `MLSTMLayer`. |
| `src/aeccm.py` | 67 | The AECCM block (global-context pooling, bottleneck, gating). |
| `src/data.py` | 111 | Split rules (`split_slices`), `WindowSet` (sliding windows), `load_dataset` (scaler fitted on train rows only). |
| `src/train.py` | 282 | `lr_at`, `EarlyStopping`, `train_epoch`, `evaluate`, `run_experiment` (run directories, resume, metrics, evidence labels). |
| `src/metrics.py` | 28 | `MetricAccumulator`: exact MSE and MAE over all predicted values. |
| `src/paper_results.py` | 12 | The paper's Table 3 numbers. Used only to print gaps; never in training or selection. |
| `scripts/run.py` | 70 | Command line for one run. `--smoke` makes a tiny labelled test run. |
| `scripts/run_queue.py` | 136 | Named job sets (`m7`, `etth1_all`, `ett_rest`, `h8b8_rest`, `no_aeccm`, `weather`, ...); skips finished runs, resumes unfinished ones, stops starting jobs after `--max-hours`. |
| `scripts/aggregate.py` | 79 | Builds the mean ± std table against the paper from `runs/*/metrics.json`. |
| `scripts/check_data.py` | 135 | Validates each dataset file (SHA-256, rows, columns, `OT` last, NaN, splits). |
| `configs/*.yaml` | | One file per dataset; values copied from the authors' released scripts. |
| `tests/` | | The unit tests (CPU only). |

## 3. Walk through the forward pass

Input `x`: shape `(B, 720, N)` (batch, look-back, variables). In `MLANet.forward` (`src/model.py`):

1. `x_n, stats = self.revin(x)`: each variable is standardised inside its window; `stats` holds the mean and variance for later.
2. `x_e = self.pre(x_n)`: the embedding turns each variable's 720 values into one 512-number token; shape `(B, N, 512)`.
3. `a = self.aeccm(x_e)`: a gate of the same shape. AECCM and the first mLSTM both read `x_e` (in parallel, not one after the other).
4. `m1 = self.mlstm(x_e)`, then `m1 = m1 * a` and `m_o = m1 + x_e`: the mLSTM reads the N tokens as a sequence; its output is multiplied by the gate and a residual is added.
   With `use_aeccm=False` (ablation A6, the paper's "w/o AECCM") the multiplication is skipped: `m_o = mLSTM(x_e) + x_e`.
5. `l_o = self.norm(m_o)`: LayerNorm.
6. `out = dropout(l_o + self.mlstm(m_o) + x_e)`: the **same** `self.mlstm` is called a second time, on `m_o` (the tensor before LayerNorm); then three terms are summed.
7. `y = self.head(out).transpose(1, 2)`: a linear layer maps 512 to the horizon H; shape `(B, H, N)`.
8. `y = self.revin.denormalize(y, stats)`: back to the original scale.

### The mLSTM in three sentences
An LSTM keeps a vector as memory; the mLSTM keeps a **matrix** `C` and updates it like a covariance (`C_t = f_t C_{t-1} + i_t v_t k_tᵀ`), reading it with a query (`h_t = C_t q_t`, divided by a normaliser).
The input gate is exponential, so a numerical stabiliser (a running maximum `m`) keeps it from overflowing. In training we use the equivalent **parallel** form (`mlstm_parallel`, xLSTM Eqs. 79 to 86) with a causal mask; `mlstm_recurrent` is the step-by-step form and a test checks they agree.

### The pyramidal embedding in three sentences
The window sizes (ETTh1: 24, 48, 72, 144) are grouped into chains (`[24, 72, 144]` and `[24, 48]`); strided convolutions shorten the 720 steps chain by chain (720 -> 30 -> 10 -> 5), and a small GRU reads each map and keeps its last hidden state.
The scales are merged from coarse to fine (each finer map is added to the upsampled coarsest map), and the GRU states are concatenated and projected to one 512-number vector per variable.
The released code also multiplies the scales by a learnable "rate" through a softmax over a single element, which is always 1, so that weighting is inert; we keep that as released.

## 4. Questions you are likely to be asked

**Q1. What problem does the paper solve, and what is its main idea?**
Long-term multivariate forecasting (predict 96 to 720 steps from the last 720). The authors argue Transformers struggle with causality and gradual evolution, and plain RNNs with long dependencies, so they build a recurrent model around the xLSTM matrix-memory cell (mLSTM) plus a convolution-and-attention module (AECCM) on top of a multi-scale GRU embedding.

**Q2. Did you copy the authors' code?**
No. The model is written independently from the paper's description and the xLSTM equations. We read the authors' released code as a specification of behaviour wherever the paper and the code disagree, and we validated our implementation by hand-computed parameter counts and unit tests.

**Q3. Where do the paper and the code disagree?**
In 13 places (`docs/ARCHITECTURE.md` section 10, also in the notebook). The main ones: the mLSTM is one layer applied twice with shared weights (the paper says stacked layers); it recurs over the variable axis, not over time; the second mLSTM reads the tensor before LayerNorm (Figure 1 shows after); Figure 2 says 8 heads and block size 8 while the scripts use 4 and 4; dropout 0.4 and the AECCM ratio are hard-coded. We follow the code for the primary result.

**Q4. How do you know the mLSTM is correct?**
Three independent checks: the recurrent and parallel implementations agree to about 3e-6; the layer is causal (changing the last token does not change earlier outputs); and the parameter count matches a hand count from the structure (813,576 for the layer, 1,620,468 for the whole ETTh1-96 model).

**Q5. Why is your parameter count 1.62 M and the paper's 1.64 M?**
The paper's size is only consistent with one shared mLSTM (two independent ones would give 2.43 M). The remaining 0.02 M is exactly what changing to 8 heads and block size 8 adds (18,440 parameters), and that setting reproduces all 12 entries of the paper's Table 4 in our hand counts. So the paper's runs probably used 8/8 while the released scripts use 4/4. We keep 4/4 as primary (it is what the scripts run) and ran 8/8 as a separate labelled experiment. This is an open question; we did not change the architecture to force a match.

**Q6. How did you avoid leakage and cherry-picking?**
The scaler is fitted on the training rows only. The checkpoint is chosen by validation MAE and the test set is evaluated once per run. Seed 2023 was fixed as primary before any result existed; ETTh1 also has seeds 2024 and 2025. No seed, checkpoint or hyper-parameter was chosen by looking at test results, and gaps above 0.005 are reported rather than tuned away.

**Q7. Are your results the same as the paper's?**
Close, not identical. On the 16 ETT configurations with seed 2023, 8 are within 0.005 of the paper on both metrics (9 when ETTh1 uses its 3-seed mean); the mean gap is about 0.005 in MSE and the largest is about 0.01. There is no overall bias: ETTm1 is better than the paper, parts of ETTm2 and ETTh2 are slightly worse. ETTh1 at horizon 720 is the least stable (seeds range from 0.449 to 0.476 in MSE). We do not claim a paper-level reproduction.

**Q8. Why might there still be differences?**
We did not test causes, but plausible ones are: the paper does not say how many runs it averages (a single run is not like-for-like with a mean); GPU non-determinism; early stopping on a noisy validation curve picks very different epochs (5 to 129); and unknown details of the original training environment. Saying "not tested" is the honest answer.

**Q9. Why MAE as the loss, and MSE/MAE as metrics?**
The released scripts train with MAE (L1) on the standardised scale; the paper reports both MSE and MAE on that scale. We follow that.

**Q10. What is RevIN and why use it?**
Each variable is standardised inside every input window and the forecast is scaled back with the same statistics. This removes level and scale drift between windows, which otherwise hurts long-horizon forecasting.

**Q11. What does early stopping do here, and what are the quirks?**
It stops when validation MAE has not improved for `patience` epochs (50 for ETTh1). As in the released scripts it only starts counting at epoch 5 (epoch 1 for Weather), and a tie counts as an improvement. The best checkpoint is reloaded before testing.

**Q12. What is the learning-rate schedule?**
`type3`: keep the base rate for the first three epochs, then multiply by 0.9 after each further epoch (`lr_at` in `src/train.py`).

**Q13. How are the train, validation and test sets built?**
ETT: 12, 4 and 4 months of 30 days (hourly: 8,640, 2,880, 2,880 rows; 15-minute sets four times more). Weather, Electricity, Traffic: 70, 10 and 20 percent. Validation and test slices start 720 rows early so that every target step has a full look-back.

**Q14. What does `--smoke` do, and why does it exist?**
It runs two short epochs on a few batches to prove the pipeline works end to end. It is automatically labelled `smoke_test` and its error is never a result.

**Q15. What are the evidence labels?**
`primary_reproduction` (the released-code behaviour, full training), `optional_experiment` (a separate variant such as 8/8, never replacing the primary), `smoke_test`. A configuration that deviates from the primary architecture cannot be labelled primary: `validate_config` raises an error.

**Q16. Why Kaggle and not your own machine?**
Training on a laptop CPU takes about 66 seconds per ETTh1 epoch; a full run needs dozens of epochs and there are many runs. The budget was fixed at zero, so we used Kaggle's free GPU (an ETTh1 run takes about 6 to 18 minutes, an ETTm run about 33 minutes). The unit tests run on the CPU only, because CUDA kernels are not bitwise deterministic.

**Q17. How does resuming work?**
After every epoch `last.pt` stores the model, optimiser, epoch, early-stopping state and random-number state. `--resume` continues from it; on CPU a resumed run reproduces an uninterrupted one exactly (tested). On GPU it is not bit-identical.

**Q18. What did you not do?**
Weather, Electricity and Traffic were not run (data validated, configs exist); ETTh2, ETTm1 and ETTm2 have one seed; no ablations (the options exist, e.g. job set `no_aeccm`); we did not execute the authors' own model side by side. All of this is stated in `docs/RESULTS_AND_DEVIATIONS.md` and in the notebook.

**Q19. What would you do next?**
Run Weather, then more seeds for horizon 720 to see whether the gap is run-to-run variation, then the 8/8 variant on all horizons and the ablations (independent second mLSTM, Figure 1 wiring, no AECCM).

**Q20. How rated is the journal?**
*Knowledge-Based Systems* (Elsevier) is Q1 in the aggregators we checked; the paper is 2025 (volume 325, article 113971). Quote SCImago or Scopus directly for an official figure.

## 5. Things to be able to show live

- Open `src/model.py` and read `MLANet.forward` aloud (section 3 above).
- Run `python -m pytest -q` (all tests pass, CPU).
- Run `python scripts/run.py --config configs/etth1.yaml --pred-len 96 --smoke` (about 30 seconds on a CPU) and show the `runs/..._smoke/metrics.json` evidence label.
- Run `python scripts/aggregate.py` to print the comparison table.
- Open `notebooks/mlanet_report.ipynb` for the explained version, or `streamlit run ui/streamlit_app.py` for the presentation.

## 6. Honest-answer rules for the exam

- If asked "is it the same as the paper?", say close but not identical, quote the counts, and name ETTh1-720 as the weakest.
- If asked about something you did not run, say it was not run; do not guess a number.
- If asked why a gap exists, say the cause was not tested, then offer the plausible candidates.
