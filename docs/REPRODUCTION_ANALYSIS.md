# mLANet Reproduction — Pre-Implementation Analysis

Paper: Jiang, Jiang, Wang, Miao. *mLANet: An efficient recurrent neural network for long-term time series forecasting.* Knowledge-Based Systems 325 (2025) 113971.
Goal: independent PyTorch re-implementation (not a copy of the authors' code). **No model code has been written.** Companion files: `ARCHITECTURE.md`, `HYPERPARAMETER_REFERENCE.md`, `OPEN_QUESTIONS.md`.

## 1. Sources and how each was used

| Source | Access | What was verified |
|---|---|---|
| Paper (all 11 pages: text, Figs. 1–10, Tables 1–9) | PDF provided | architecture description, equations, results, ablations |
| Authors' repo `jiangjihua8/mLANet` (Apache-2.0; 1 snapshot of default branch, downloaded as zip to a scratch folder) | read statically | model, layers, data loader, trainer, scripts, defaults |
| PRformer paper (arXiv 2408.10483) and repo `usualheart/PRformer` | abstract + implementation-detail sections read; repo read statically | PRE design, PRE code diff vs mLANet, baseline hyper-parameters |
| xLSTM paper (arXiv 2405.04517, ref. [21]) | read §2.3 (Eqs. 18–27) and App. A.3 (Eqs. 71–86) after approval | released cell = xLSTM parallel stabilised form; gate inputs and SiLU output gate are block-level choices (see `ARCHITECTURE.md §4.2`) |

Limits of this analysis:
- The authors' code was **not executed** (running downloaded code was not authorised). Tensor shapes, window partitions and parameter counts are derived by hand; they are written as unit-test targets rather than observed facts. The hand count reproduces paper Table 4 to within a constant 0.02 M (§3, below).
- Paper Table 2 colour coding (best/second best) is not visible in the extracted PDF; best-result claims were checked from the numbers.
- The repo is a single snapshot; whether it equals the code used for the paper's numbers is unknown (no tags/releases). The README says the code is "built on PRformer" and the data are on Google Drive.

## 2. What the model actually is (summary)

Per sample, each of the N variates is encoded independently by PRE (conv pyramid + GRUs, from PRformer) into a D-dim token; the N tokens are then processed by a **single mLSTM block applied twice (shared weights) along the variate axis**, gated by a global-context block (AECCM), with residuals, a LayerNorm, dropout 0.4, and a `Linear(D→H)` head applied to every token; RevIN wraps the whole thing. See `ARCHITECTURE.md §1`.
So mLANet ≈ PRformer with the 3–5-layer Transformer encoder replaced by one mLSTM block + AECCM. This is consistent with the small parameter count (1.6–2.0 M vs 16.9 M for the "mLANet-transformer" variant, Table 4, whose parameters are dominated by `d_model=720` encoder layers).

## 3. Verification results

| Check | Result |
|---|---|
| Parameter count ETTh1 H=96 | hand 1.620 M vs paper 1.64 M with the scripts' 4 heads/block 4; constant −0.02 M at all horizons. Two independent mLSTMs would give ≈ 2.43 M → **rejected**; one shared instance matches. **Unresolved, but H-17:** with 8 heads / block 8 (Fig. 2 caption) the hand count matches 12/12 Table 4 entries (ETTh1, ETTm2, Weather × 4 horizons). Not adopted for the primary model by decision; see `ARCHITECTURE.md §8` |
| Paper window-length claims | `seq_len=660` (Electricity) requires the 5-window list `22 44 66 88 132` whose PRE width is 510, matching the hard-coded `Linear(510, D)` → code consistent with paper text on 660 |
| PRE concat width = D | holds for the five shipped (D, windows) settings; breaks for any other combination (hard-coded special cases) |
| Test-set leakage | none: checkpoint chosen by validation MAE; test evaluated per epoch only for logging |
| Scaler leakage | none: StandardScaler fit on train rows only |
| Reported-number consistency | Tables 2/3/4/5/6 agree to ±0.001; no variance given (single run) |

## 4. Reproduction risks

Each item is either a fact [R]/[P] or marked **ASSUMPTION**.

### 4.1 Ambiguous or incorrect paper descriptions
1. **Mixed-up depth**: the text describes "stacked/two-layer mLSTM, second layer refines the first's output" [P]; code reuses one module. **ASSUMPTION-1**: follow code (supported by Table 4 param counts).
2. **Temporal causality claim** vs variate-axis recurrence in code. **ASSUMPTION-2**.
3. **AECCM description** ("1D→2D by splitting the sequence length", "3×3 conv captures local dependencies between time and features") does not match the code (flat reshape on the embedding; 1×1 context map). **ASSUMPTION-3**.
4. **Fig. 1 residual wiring** is ambiguous (which tensors feed the final ⊕, whether mLSTM #2 sees pre- or post-LayerNorm). Code: `LN(m_out) + mLSTM(m_out) + x`. **ASSUMPTION-4**.
5. **Fig. 2 numbers** (8 heads, block size 8, PF=2) vs scripts (4/4/1.0). Code wins. **ASSUMPTION-5b**.
6. Eqs. (1)–(10) are generic xLSTM equations (some with typographic losses, e.g. Eq. (4) numerator); the code uses the stabilised log-space form. **Equations in the paper are not implementable as printed → implement from the xLSTM paper / code semantics.**
7. Table 1 gives ETTm at 5 min (is 15 min).
8. "Data availability: provided GitHub link to the data and code" — data is on a Google Drive link in the README.

### 4.2 Missing hyper-parameters (absent from the paper, present only in the repo)
Optimiser, learning rate, batch size, epochs, patience, LR schedule, dropout, d_model, number of heads, block sizes, window lists (`convWindows`, which are dataset-specific and decisive), PRE temperature, conv channels, seeds, split ratios, scaling. All must come from [R] → the reproduction is only as good as the assumption that the repo scripts = paper runs (**ASSUMPTION-5**).

### 4.3 Differences between paper and repository
See `ARCHITECTURE.md §10` (D1–D13). The most consequential: D1 (shared mLSTM), D2 (variate axis), D3 (AECCM semantics), D6/D7 (hard-coded dropout/AECCM params; CLI flags ignored).

### 4.4 Potential implementation mismatches (things easy to get subtly wrong)
- PRE chain construction/order of concatenated GRU outputs and `rateParameter` indices; reused smallest window; padding after nearest-neighbour upsampling; coarse-map-only upsampling (no accumulation).
- **`rateParameter` mixing is inert in the release** (softmax over a singleton axis ⇒ weights ≡ 1, zero gradient); our primary model replicates this, ablation A5 implements the intended softmax over scales.
- No activation between PRE convs and no PRE dropout (although declared).
- mLSTM: forget gate = sigmoid in log-space, `1/√DH` key scale (not `1/√E`), `exp(−m)` normaliser floor, `GroupNorm`-style head norm with `1+w` weight, bias-free norm, gate input = concat(q,k,v), conv on `x_m` for q/k but not v, SiLU output gate, learnable skip, dropout on `proj_down` output, `proj_up` rounding to multiples of 64 (Traffic: 880→896).
- AECCM flat `reshape` (not permute) and `ratio=0.5` hard-code.
- RevIN reverse asymmetry (`var.sqrt()` unclamped).
- Mask buffer `context_length ≥ N`; causal ordering over variates → **column order matters**; custom datasets move `OT` to the last column.
- Same `mLSTM` object called twice: dropout masks differ per call; gradients accumulate on shared weights.
- Evaluation: standardised-space metrics; `drop_last=True` in val/train loaders (partial last batch dropped); test at batch size 1.
- Early stopping only active from the 5th epoch (except Weather).
- Nondeterminism: seed 2023 but cuDNN GRU/conv nondeterministic; `num_workers=10`.
- LR schedule indexing (`adjust_learning_rate(optimizer, epoch+1, …)`).
- Python/pandas drift: `df.drop(['date'], 1)` (positional axis) in the repo's time-feature branch fails on pandas ≥ 2; irrelevant for us (timestamps unused).

### 4.5 Claims likely not reproducible as stated
- "State of the art on all seven datasets": by the paper's own Tables 2–3, PRformer is better on Traffic and Electricity at every horizon.
- Cross-method comparison in Table 2 is unequal (baselines at look-back 96 from APDNet; mLANet at 720). Table 3's re-run baselines at 720 show signs of being untuned (e.g. TimeMixer ETTh2-720 MSE 27.667).
- "AECCM significantly improves accuracy" is not supported by Table 6 on ETTm2; gains elsewhere are within what single-run noise could produce (no seeds/variance).
- Efficiency claims (Table 4, Figs. 4–6) compare to a Transformer variant (`d_model=720`, 5 layers per PRformer's ETTh1 script) and to baselines on a 4090 — hardware-specific; we can only reproduce ratios.

### 4.6 GPU memory and compute
See `HYPERPARAMETER_REFERENCE.md §7`. Local machine has **no CUDA GPU** (AMD integrated graphics, 15 GB RAM). Full reproduction of Electricity/Traffic requires a rented/cloud GPU. **ASSUMPTION-6.**

### 4.7 Dataset availability and preprocessing risks
- Only ETT is reachable programmatically (bundled in PRformer's repo); Weather, Electricity, Traffic need a manual Google-Drive download (links in READMEs). File integrity/version unknown → verify shapes: ETTh 17,420×8, ETTm 69,680×8, Weather 52,696×22, Electricity 26,304×322, Traffic 17,544×863 (cols incl. `date`).
- Electricity window list rationale ("22 records per day, missing 6–8 o'clock") contradicts an hourly file with 26,304 rows (=1,096 days × 24) — to be checked on the actual file; if false, `22 44 66 88 132` is merely a tuned set and not a data property.
- Column order must be exactly as the CSV (variate-causal mLSTM).
- Weather has `OT` last; Electricity and Traffic should also have `OT` last — verify, otherwise the loader's reordering changes the variate order.

### 4.8 Project-scaffold state (repo at `d:\mlanet-reproduction`)
`src/*.py` and `configs/etth1.yaml` are empty placeholders (renamed from a previous project's files); `app/` contains empty Streamlit placeholders; `requirements.txt` lists `streamlit` and no `einops`; `data/`, `checkpoints/` are git-ignored. No decisions needed now, but `app/` and Streamlit are out of scope unless requested (Q13).

## 5. Proposed reproduction plan (pending approval)

1. Implement and unit-test components in isolation (RevIN, window partition + PRE shapes, mLSTM parallel form vs recurrent form equivalence, AECCM, full model) against the shape/param targets in `ARCHITECTURE.md`; CPU only.
2. Data pipeline + split-boundary tests (row counts above).
3. Train ETTh1 (cheap) at all four horizons; compare with Table 3 (tolerance to be agreed).
4. Extend to ETTh2, ETTm1/2, Weather; Electricity/Traffic only if GPU is available.
5. Ablations that are cheap and informative: (a) shared vs independent 2nd mLSTM, (b) mLSTM without AECCM (Table 6), (c) PRformer-style baseline (PRE + encoder) as a like-for-like control.
