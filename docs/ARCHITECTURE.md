# mLANet — Architecture Specification (pre-implementation)

Status: **analysis only, no model code written.** Every statement is tagged with its source:

- **[P]** = stated in the paper (Jiang et al., Knowledge-Based Systems 325 (2025) 113971).
- **[R]** = observed by reading the authors' public repository (`jiangjihua8/mLANet`, default branch, read statically).
- **[PR]** = PRformer paper (arXiv 2408.10483) / repository (`usualheart/PRformer`).
- **[X]** = xLSTM paper (Beck et al., 2024), cited by the authors as ref. [21]; used only for the mLSTM equations.
- **ASSUMPTION-n** = unresolved point; see `OPEN_QUESTIONS.md`.

Verification status: the repository code was read, **not executed** (execution of downloaded code was not authorised in this session). Parameter counts below are hand-computed from the code and compared against paper Table 4.

Notation: `B` batch, `L` look-back (seq_len), `N` number of variates, `H` forecast horizon (pred_len), `D` d_model, `C` AECCM "channels" (= `inplanes` = 8).

---

## 0. Four-way taxonomy (approved strategy, see `OPEN_QUESTIONS.md` decisions log)

Every component is described at four levels. **Only the "Primary reproduction" column is what we build first and report as the main result.** It reproduces the *released code's behaviour*; it is **not** claimed to be paper-faithful where paper and code disagree. The "Optional alternative" column are ablations, built only after the primary model works.

| Component | (1) Paper-reported | (2) Released-code behaviour | (3) **Primary reproduction** | (4) Optional alternative / ablation |
|---|---|---|---|---|
| mLSTM depth | stacked / two layers (Sec. 1, 3) | 1 module, called twice, shared weights | **= (2)** `mlstm.share_weights=true` | A1: independent second mLSTM (`share_weights=false`) |
| mLSTM sequence axis | "temporal continuity/causality" | variate tokens (S=N), causal over CSV column order | **= (2)** | none (paper gives no usable definition of a time-axis variant; not planned) |
| mLSTM heads / qkv block size | Fig. 2: 8 / 8 | scripts: 4 / 4 | **4 / 4 (scripts)**; both values exposed in config | A4: 8 / 8 — hand-computed parameter counts match Table 4 in 12/12 cases (§8); run on ETTh1-96 to compare |
| mLSTM equations | xLSTM Eqs. 19–27 (single cell) | xLSTM parallel stabilised form (App. A.3 Eqs. 79–86), multi-head, per-head scalar gates from `[q;k;v]` | **= (2)**, derived from the xLSTM paper and unit-tested against the recurrent form | – |
| Output gate | `σ(W_o x)` | `SiLU(z)` (xLSTM block structure) | **= (2)** | – |
| Wrapper | Fig. 2: pre-LN residual block | no pre-LN, no outer residual inside the layer (residual is in `Model`) | **= (2)** | – |
| AECCM input | raw series `(B,N,L)→(B,C,N,L/C)` | embedding `(B,N,D)` flat `reshape` → `(B,8,N,D/8)` | **= (2)** `aeccm.mode="flat_reshape"` | A3: `aeccm.mode="channel_split"` — `(B,N,D)→(B,N,C,D/C)→permute→(B,C,N,D/C)` (our interpretation; paper's raw-series variant is under-specified) |
| AECCM present | yes; Table 6 also reports a "w/o AECCM" variant | yes | **= (2)** `use_aeccm=true` | A6: `use_aeccm=false` — `m_out = mLSTM(x) + x` (AECCM removed, paper Table 6); job set `no_aeccm` |
| AECCM 3×3 branch | "captures local time/feature dependencies" | acts on 1×1 context map | **= (2)** (kernel kept 3×3, padding 1) | – |
| AECCM `ratio` / `inplanes` | 0.25 (script flag) | hard-coded 0.5 / 8 | **= (2)** 0.5 / 8 | – |
| Residual wiring | Fig. 1 (ambiguous) | `LN(m_out)+mLSTM(m_out)+x` | **= (2)** `wiring="released"` | A2: `wiring="fig1"` — mLSTM#2 fed by `LN(m_out)`; final sum `m2 + m_out + x` (our reading of the figure) |
| Dropout | not stated | 0.4 (in mLSTM) and 0.4 (final) | **= (2)** | – |
| PRE | PRformer | PRformer-derived (§3) | **= (2)** (independent re-implementation from PRformer paper + behaviour) | – |
| PRE scale mixing | softmax with temperature over scales (PRformer) | softmax over a singleton axis ⇒ weights ≡ 1, rate parameter dead (§3.4) | **= (2)** `pre.mix_mode="released"` | A5: `mix_mode="intended"` (softmax over scales, τ=0.002) |
| RevIN | ref. [36] | affine, per-variate, as §2 | **= (2)** | – |
| Head | not detailed | shared `Linear(D→H)` | **= (2)** | – |
| Param count (ETTh1, H=96) | 1.64 M | 1.620 M with scripts' 4/4; 1.639 M with 8/8 | whatever the primary config yields (1.620 M); **not adjusted** | A4 yields 1.639 M |

Implementation code must never silently choose between columns: every non-(2) behaviour is behind an explicit config flag whose default is the primary-reproduction value, and every flag is listed in `IMPLEMENTATION_PLAN.md §4`.

---

## 1. Top-level data flow (what the repo actually does) [R]

Paper Fig. 1 [P] shows: RevIN → Pyramidal RNN Embedding → (AECCM ⊗ mLSTM #1) → ⊕ skip → LayerNorm → mLSTM #2 → ⊕ → Dropout → Linear.

The repository's `Model.forecast` is the ground truth for what produced the paper's numbers (see §10 for discrepancies):

```
x_enc            (B, L, N)
 └─ RevIN.forward                       -> x_n (B, L, N), reverse_fn          # per-instance, per-variate
 └─ PRE(x_n)                            -> x   (B, N, D)                       # variates become tokens
 ├─ a_out = AECCM(x)                    -> (B, N, D)
 ├─ m1    = mLSTM(x)                    -> (B, N, D)
 ├─ m_out = m1 * a_out + x              -> (B, N, D)                           # element-wise product + residual
 ├─ l_out = LayerNorm(m_out)            -> (B, N, D)
 ├─ m2    = mLSTM(m_out)                -> (B, N, D)   # SAME module instance (shared weights) as m1; input is m_out, NOT l_out
 ├─ out   = Dropout(0.4)(l_out + m2 + x)-> (B, N, D)
 └─ y     = Linear(D -> H)(out)         -> (B, N, H) -> permute -> (B, H, N)
 └─ reverse_fn(y)                       -> (B, H, N)   # denormalise
return y[:, -H:, :]                      (B, H, N)
```

Key facts that differ from the paper's prose (details in §10):
1. **One** `mLSTMLayer` instance is applied **twice** (weights shared). Not "stacked two-layer mLSTM".
2. The mLSTM's sequence axis is the **variate axis** (`S = N` tokens), not time. Its causal mask therefore imposes an ordering over **variates**.
3. AECCM acts on a flat-memory reshape of the **embedding** `(B,N,D) -> (B,8,N,D/8)`, not on the raw `(B,N,L) -> (B,C,N,L/C)` series.

---

## 2. RevIN [R] (paper ref. [36])

Own re-implementation in `model/mLAN.py` (lucidrains-style), affine parameters per variate.

| Item | Value |
|---|---|
| Parameters | `gamma` (N,1) init 1, `beta` (N,1) init 0 |
| Statistics | mean and **biased** variance over the **time** axis of each (sample, variate) |
| Forward | `x̂ = (x − mean) · rsqrt(clamp(var, min=eps)) · gamma + beta`, `eps = 1e-5` |
| Reverse | `ŷ = ((y − beta) / (sign(gamma)·clamp(|gamma|, min=eps))) · sqrt(var) + mean` |
| Shapes | in `(B,L,N)` → internal `(B,N,L)` → out `(B,L,N)`; reverse takes `(B,H,N)` |

Note: `var` is clamped in the forward (`rsqrt`) but **not** in the reverse (`var.sqrt()`); asymmetric for constant windows (reverse gives `mean`). Minor.

Data is **also** globally standardised by the dataset loader (StandardScaler fitted on the training split). RevIN is applied on top of that. [R]

---

## 3. Pyramidal RNN Embedding (PRE) [PR][R]

Reference: PRformer, Yu et al. 2024 (arXiv 2408.10483, code `usualheart/PRformer`). mLANet's `PyramidalRNNEmbedding.py` is a near-copy: the only functional diff is the output linear layer (`Linear(510, D)` special case for 5 windows and `D != 880`). Dropout (`p=0.1`) and ReLU are constructed but **never applied** in `forward` (dead code), and `Conv1dBlock.forward` returns the conv output with **no activation**. [R]

### 3.1 Pyramid construction (`splitWindowList`)
Input: list of windows (e.g. `[24,48,72,144]`). Greedy partition into **chains** where each element divides the next:

```
repeat until every window is labelled:
    scan windows from largest to smallest; start a chain with the first unlabelled one;
    append a smaller window w if (last_in_chain % w == 0) and (w is unlabelled OR w is the smallest/first index)
    sort chain ascending
```
Worked results (hand-derived, to be unit-tested against these):

| Dataset | windows | chains | window_count |
|---|---|---|---|
| ETTh1/h2 | 24 48 72 144 | `[24,72,144]`, `[24,48]` | 5 |
| Weather | 6 24 48 144 | `[6,24,48,144]` | 4 |
| ETTm1/m2 | 4 16 32 96 | `[4,16,32,96]` | 4 |
| Electricity | 22 44 66 88 132 | `[22,66,132]`, `[22,44,88]` | 6 |
| Traffic | 24 48 72 96 144 | `[144,72,24]→[24,72,144]`, `[24,48,96]` | 6 |

The smallest window is reused (the `i == 0` clause) in every chain after the first; chains do **not** share conv layers.

### 3.2 Per-window GRU width
`hidR[w] = int((D // len(windows)) / (#occurrences of w across chains))`. Occurrence count is 2 for the reused smallest window, so its width is halved.
Example ETTh1 (`D=512`, 4 windows → 128): `hidR = {24:64, 48:128, 72:128, 144:128}`; concat width = 128+128+64 (chain A) + 128+64 (chain B) = **512**.
Electricity (`512//5 = 102`): `{22:51, 44:102, 66:102, 88:102, 132:102}` → 255+255 = **510** — which is why the authors hard-code `Linear(510, D)`. Traffic (`D=880`, `880//5=176`) → 880. **Any other (D, #windows) combination silently produces a concat width ≠ D and crashes** — the implementation must compute the width instead of hard-coding it.

### 3.3 Per-chain computation (series treated channel-independently)
Input `(B,L,N)` → `permute/reshape` → `(B·N, 1, L)`.

For a chain `[w_0 < w_1 < … < w_k]` (conv_channels fixed at **128**, `[R]`):
- Conv `j`: `Conv1d(in = 1 if j==0 else 128, out = 128, kernel = w_j / w_{j-1} (w_{-1} := 1), stride = kernel)`; **no** padding/activation. Output length `⌊(T_in − k)/k⌋ + 1`.
- GRU `j`: `GRU(input=128, hidden=hidR[w_j], batch_first=True)`, 1 layer, zero initial state; reads the conv map as `(B·N, T_j, 128)`; we keep only the **final hidden state** `h_n (1, B·N, hidR)`.
- Top-down fusion (coarsest → finest): coarsest GRU reads its own conv map. For each finer level: `up = nearest_interpolate(up_prev, scale = w_prev/w_cur)`; if `len(up) ≠ len(conv_map_cur)` the last time step of `up` is **repeated** to pad (occurs because of floor in strided convs; e.g. ETTm: 7→21 vs 22, 22→44 vs 45); `rnn_input = up + conv_map_cur`. **`up` is not updated to include intermediate levels** (it is only the upsampled coarsest map) — a quirk of the reference code. [R]
- Output of each GRU `(1,B·N,hidR) → reshape (B, N, hidR)`.

### 3.4 Mixing
`rate = softmax(rateParameter / τ)` with `rateParameter ∈ R^{window_count×1}` initialised `1/window_count` and `τ = 0.002` (`--rnnMixTemperature`). Each GRU output is scaled by its weight; outputs are concatenated **in append order** (per chain, coarsest→finest, chains in construction order) along features; then `Linear(width→D)`.
**CORRECTION (found while implementing M2; replaces the earlier "uniform 1/count, amplified by 1/τ" claim):** `rateParameter` has shape `(window_count, 1)` and the released code applies `softmax(..., dim=-1)`, i.e. over the **singleton** axis. A softmax over one element is exactly 1, so every scale is multiplied by **1** (not `1/count`), the parameter has an exactly-zero gradient and is never learned; τ has no effect. The parameter still exists (it is counted in the 755,845 / 1.620 M totals). This is mathematically certain (static analysis; confirmed by our unit test on our own implementation, not by running the released code). The same line exists in PRformer's code, so PRformer's "temperature-weighted multi-scale mixing" is likewise inactive in the released code. Primary reproduction: `mix_mode="released"` (weights ≡ 1). Ablation **A5**: `mix_mode="intended"` (softmax over the scale axis, as the PRformer paper describes). To be re-confirmed by the M6 oracle fixtures.

### 3.5 Shapes, ETTh1 (L=720, N=7, B samples)
| Stage | Chain A `[24,72,144]` | Chain B `[24,48]` |
|---|---|---|
| input | (B·7, 1, 720) | same |
| conv0 (k=24,s=24) | (B·7,128,30) | (B·7,128,30) |
| conv1 | k=3 → (·,128,10) | k=2 → (·,128,15) |
| conv2 | k=2 → (·,128,5) | – |
| GRU outputs | 144:`(B,7,128)` ← 5 steps; 72:`(B,7,128)` ← 10 steps; 24:`(B,7,64)` ← 30 steps | 48:`(B,7,128)` ← 15 steps; 24:`(B,7,64)` ← 30 steps |
| concat | width 512 → `Linear(512,512)` → **(B, 7, 512)** | |

---

## 4. mLSTM layer [R], equations from [X]; paper eqs. (1)–(10) [P]

The authors' `layers/mlstm/*` is NXAI's xLSTM `mLSTMLayer` (file headers: "Copyright NXAI GmbH") with: no outer pre-LN / residual wrapper (the repo's `block.py` imports non-existent modules and is dead), `bias=True`, `proj_factor=1.0`, `num_heads=4`, `qkv_proj_blocksize=4`, `conv1d_kernel_size=8`, `dropout=0.4` (hard-coded), `context_length=512` (880 for Traffic).

### 4.1 Layer dataflow (`S = N` tokens; `E = D`; `I = inner dim = round_up(proj_factor·E, 64) = 512`)
```
x (B,S,E)
 proj_up: Linear(E -> 2I, bias)                         -> (B,S,2I) -> split -> x_m (B,S,I), z (B,S,I)
 x_c  = SiLU(CausalDepthwiseConv1d(k=8)(x_m))           # conv over the S axis, left-padded k-1, channel-wise (groups=I)
 q    = BlockDiagLinear(x_c)   [I/4 = 128 blocks, each 4->4, bias]
 k    = BlockDiagLinear(x_c)
 v    = BlockDiagLinear(x_m)                            # v bypasses conv/SiLU (consistent with Fig. 2 caption)
 h    = mLSTMCell(q,k,v)                                # (B,S,I)
 h    = h + learnable_skip(I,) * x_c                    # init 1
 h    = h * SiLU(z)                                     # output gate (paper eq.10 writes sigmoid)
 y    = Dropout(0.4)(Linear(I -> E, bias)(h))
```

### 4.2 Cell (parallel/training form) — mapping equations → tensor ops
Heads `NH=4`, head dim `DH = I/NH = 128`. `q,k,v → (B,NH,S,DH)`.
Gate pre-activations are **scalar per head**, computed from the concatenation `[q;k;v]` (width `3I`): `ĩ, f̃ = Linear(3I -> NH)` → `(B,NH,S,1)`.

| Math (xLSTM) | PyTorch op in the parallel form |
|---|---|
| `f_t = σ(f̃_t)` | `log_f = logsigmoid(f̃)`; `F = cumsum(log_f, dim=S)` with a leading zero |
| `i_t = exp(ĩ_t)` | kept in log-space: `ĩ` |
| decay `D̃_{ij} = Σ_{k=j+1..i} log f_k + ĩ_j` (`j ≤ i`) | `D̃ = (F_i − F_j) + ĩ_j`, masked with `−inf` above the diagonal |
| stabiliser `m_i = max_j D̃_{ij}` | `m = D̃.max(-1)`; `D = exp(D̃ − m)` → all exponents ≤ 0 (**numerical stabilisation**) |
| `C = (Q Kᵀ/√DH) ⊙ D` | `qk = q @ (k/√DH)ᵀ`; `C = qk * D` |
| normaliser `n_i = max(|Σ_j C_ij|, e^{−m_i})` | `torch.maximum(C.sum(-1).abs(), exp(−m))`; `C ← C/(n+1e-6)` |
| `h̃ = C̃ V` | `C @ v` → `(B,NH,S,DH)` |
| out norm | `MultiHeadLayerNorm` = `GroupNorm(NH groups)` over `(NH·DH)` per token, weight `1+w` (init 0), **no bias** |

Equivalent recurrent form (used only for `step`, inference): `m_t = max(log f_t + m_{t−1}, ĩ_t)`, `c_t = f'c_{t−1} + i'·(k/√DH) vᵀ`, `n_t = f'n_{t−1} + i'·k/√DH`, `h_t = qᵀc_t / (max(|qᵀn_t|, e^{−m_t}) + ε)`. [R][X]
Paper eqs. (1)–(10) [P] are the xLSTM single-cell equations (xLSTM Eqs. 18–27, read in this session). Relation to the code, after reading xLSTM §2.3 and App. A.3:
- (a) `max{|ηᵀψ|, 1}` (paper, xLSTM Eq. 21/76) vs `max(|b|, e^{−m})` (code): **not a discrepancy** — xLSTM Eq. 77/84 is exactly the stabilised form; the two are mathematically identical. The parallel form implemented by the code is xLSTM Eqs. 79–86 line by line (`D̃ = logF + Ĩ`, row-max `m`, `D' = exp(D̃−m)`, `C̃' = QKᵀ/√d ⊙ D'`, `n = max(|ΣC̃'|, e^{−m})`).
- (b) key scale `1/√d`: xLSTM says `d` is the head dimension → `1/√DH` (DH=128) in code; the paper's phrase "d = dimension of the key vector" is consistent with that when read per head. Not a discrepancy.
- (c) output gate: paper/xLSTM Eq. 27 `σ(W_o x)`; code `SiLU(z)` — this is the xLSTM *block* (Fig. 3/11: Swish-gated pre-up-projection block), not the cell. Difference between the paper's equation list and the released block; documented, kept.
- (d) gate pre-activations: xLSTM Eq. 25–26 `w_iᵀ x_t`; code computes per-head scalars from the concatenation `[q;k;v]` (a design of the released xLSTM code, not in the paper's equations). **Discrepancy between mathematical formulation and released code**; primary reproduction follows the code.
- (e) forget gate "σ or exp": code uses sigmoid (log-sigmoid in the parallel form).
- (f) Our derivation target: implement the **recurrent** form (xLSTM Eqs. 19–27 with Eq. 15-style stabiliser) as the mathematical oracle, and the **parallel** form (Eqs. 79–86) for training; unit test asserts they agree to float tolerance.

### 4.3 Initialisation [R]
`proj_up`: N(0, √(2/(5E))) ; `proj_down`: N(0, 2/(num_blocks·√E)), `num_blocks=1`; q/k/v block weights N(0, √(2/(5·E))) (uses E, not I); biases 0; `learnable_skip=1`; `fgate.weight=0`, `fgate.bias=linspace(3,6,NH)`; `igate.weight=0`, `igate.bias~N(0,0.1)`; conv: PyTorch default.

### 4.4 Sequence-axis caveat (important)
`S` is the number of **variate tokens**; the causal mask and the causal conv therefore make token `i` see only variates `0..i` in **CSV column order**. For ETT the column order is `HUFL,HULL,MUFL,MULL,LUFL,LULL,OT`. The paper text describes the mLSTM as modelling temporal causality [P], but in the code all temporal modelling happens inside PRE (conv + GRU). → ASSUMPTION-2 / Q2.
The `context_length` argument only sizes a boolean mask buffer; it must satisfy `context_length ≥ N` (512 ≥ 321; 880 ≥ 862).

---

## 5. AECCM [P] Fig. 3 / [R] `layers/AECCM.py`

The module is, structurally, a **GCNet global-context block** (attention pooling → bottleneck transform → broadcast add) with an additional 3×3 branch. (GCNet is not cited by the paper — reference to be confirmed, Q3.)

Constructed as `AECCM(configs, inplanes=8, ratio=0.5)` — **hard-coded in `Model`**; the CLI flags `--inplanes 8 --ratio 0.25 --channels 8` are parsed but **ignored**. So `planes = int(8·0.5) = 4`. [R]

Forward, for input `x (B,N,D)`:
1. **"Reshape layer"**: `x.reshape(-1, 8, N, D/8)` → `(B, 8, N, 64)` for D=512. This is `Tensor.reshape` (memory reinterpretation), **not** a permute: element `(n,f)` goes to channel `c = ⌊(n·D+f)/(N·D/8)⌋`. Channels therefore mix tokens and features. (Paper says `(B,N,L) → (B,C,N,L/C)` on the raw series.) → ASSUMPTION-3.
2. **Spatial attention** (`spatial_attention`): `mask = Conv2d(8→1,1×1)(x)` → `(B,1,N·64)` → `softmax` over positions; `context = Σ_pos x[:, :, pos] · mask[pos]` → `(B, 8, 1, 1)`.
3. **Branch 1** (1×1): `Conv2d(8→4,1) → LayerNorm([4,1,1]) → ReLU → Conv2d(4→8,1)`.
   **Branch 2** (3×3, pad 1): `Conv2d(8→4,3) → LayerNorm([4,1,1]) → ReLU → Conv2d(4→8,3)`.
   Both act on the **1×1 context map**, so the 3×3 kernels see only zero padding plus the centre tap (8 of 9 taps are dead weight); `LayerNorm([4,1,1])` normalises across the 4 planes.
4. **Fusion**: `conv_out = Conv2d(8→8,1×1)(branch1 + branch2)` → `(B,8,1,1)`.
5. **Residual**: `out = x + conv_out` (broadcast over `N × 64`), `reshape(-1, N, D)`.

Net effect: `a_out = x + (per-sample, per-chunk constant vector)`; consumed as `m_out = mLSTM(x) ⊙ a_out + x`.
Parameters (hand count, `planes=4`): conv_mask 9 + branch1 84 + branch2 596 + conv1 72 = **761**. (With the CLI `ratio=0.25` → planes=2 it would differ; the repo does not use it.)

---

## 6. LayerNorm, dropout, head [R]
- `LayerNorm(D)` default affine, `eps=1e-5`.
- Dropout: `0.4` after the final sum (hard-coded); `0.4` inside each mLSTM call (hard-coded, `proj_down` output). The CLI `--dropout 0.1` only reaches PRE where it is unused.
- Head: `Linear(D → H, bias=True)`, **shared across variates**; applied to `(B,N,D)` → `(B,N,H)`; `permute(0,2,1)[:, :, :N]` → `(B,H,N)` (the slice is a no-op without covariates).

## 7. Shape summary per dataset (look-back L, tokens N)
| Dataset | L | N | D | PRE concat | AECCM view | mLSTM `S`,`I`,`NH×DH` | Head |
|---|---|---|---|---|---|---|---|
| ETTh1/h2 | 720 | 7 | 512 | 512 | (B,8,7,64) | 7, 512, 4×128 | 512→H |
| ETTm1/m2 | 720 | 7 | 512 | 512 | (B,8,7,64) | 7, 512, 4×128 | 512→H |
| Weather | 720 | 21 | 512 | 512 | (B,8,21,64) | 21, 512, 4×128 | 512→H |
| Electricity | 660 | 321 | 512 | 510→512 | (B,8,321,64) | 321, 512, 4×128 | 512→H |
| Traffic | 720 | 862 | 880 | 880 | (B,8,862,110) | 862, 880 (→ round_up 64 = 896!), 4×224 | 880→H |

Traffic caveat: `I = ceil(1.0·880/64)·64 = 896 ≠ 880`; `proj_down` maps 896→880, `proj_up` 880→1792, q/k/v blocks `896/4 = 224` heads, `DH = 896/4 = 224`, and the gate input is `3·896`. The implementation must reproduce this rounding rule (ASSUMPTION-6) — it silently changes the parameter count for Traffic.

## 8. Parameter count cross-check (hand-computed, ETTh1, H=96)
| Block | Params |
|---|---|
| PRE (convs 320,768+172,416 incl. GRUs; rate 5; out-linear 262,656) | 755,845 |
| mLSTM (single instance) | 813,576 |
| AECCM | 761 |
| RevIN (N=7) | 14 |
| LayerNorm | 1,024 |
| Head `512·96+96` | 49,248 |
| **Total** | **1,620,468 ≈ 1.62 M** |

Paper Table 4: 1.64 M (H=96), 1.69 M (192), 1.76 M (336), 1.96 M (720). Hand counts with the **scripts' configuration (4 heads, block 4)**: 1.620 / 1.670 / 1.743 / 1.941 M — a constant ≈ 0.02 M offset at every horizon. Two instances of mLSTM would add 0.81 M, so the paper's counts are consistent with **one shared mLSTM** (supports §1 item 1).

**Status: UNRESOLVED (kept open by decision), with a candidate explanation (hypothesis H-17, unconfirmed).** If the mLSTM uses `num_heads=8` and `qkv_proj_blocksize=8` (the values written in the paper's Fig. 2 caption), the count rises by exactly +18,440 (gate linears `2×(1536·4)=+12,296`; q/k/v block weights `3×(512·8−512·4)=+6,144`). Hand-computed totals:

| Dataset | H=96 | 192 | 336 | 720 | Paper Table 4 |
|---|---|---|---|---|---|
| ETTh1, 4/4 | 1.620 | 1.670 | 1.744 | 1.941 | 1.64 / 1.69 / 1.76 / 1.96 ✗ |
| ETTh1, **8/8** | 1.639 | 1.688 | 1.762 | 1.959 | ✓✓✓✓ |
| ETTm2, **8/8** | 1.690 | 1.740 | 1.814 | 2.011 | 1.69 / 1.74 / 1.81 / 2.01 ✓✓✓✓ |
| Weather, **8/8** | 1.691 | 1.740 | 1.814 | 2.011 | 1.69 / 1.74 / 1.81 / 2.01 ✓✓✓✓ |

12/12 Table 4 entries match under 8/8; 0/12 under 4/4. Interpretation (not asserted as fact): the runs behind Table 4 probably used 8 heads / block 8, whereas the released scripts say 4 / 4 — an additional paper-vs-repo discrepancy (D5 extended). We do **not** alter the primary architecture to force a match; the 8/8 variant (A4) is a config option and will be evaluated on ETTh1-96 to see which setting is closer to the reported accuracy. All numbers above are hand arithmetic from reading the code, not measured; the unit test will assert them exactly.

## 9. Losses / outputs [P][R]
Train loss: MAE (`L1Loss`) on the standardised scale; validation criterion for early stopping is also MAE. Reported MSE/MAE are computed on the standardised scale (the `--inverse` flag is off). Details in `HYPERPARAMETER_REFERENCE.md`.

## 10. Paper ↔ repository discrepancy register
| # | Paper statement | Repository behaviour | Impact |
|---|---|---|---|
| D1 | "stacks multiple mLSTM layers", two-layer hierarchy (Sec. 1, 3) | one `mLSTMLayer`, applied twice with shared weights | architecture + param count |
| D2 | mLSTM models temporal continuity/causality | recurrence/causal mask over variate tokens | semantics |
| D3 | AECCM input `(B,N,L)→(B,C,N,L/C)`, 3×3 conv "captures local dependencies between time and features" | acts on embedding, flat reshape, global-context map is 1×1 so 3×3 = centre tap | semantics |
| D4 | Fig. 1: 2nd mLSTM after LayerNorm | 2nd mLSTM takes `m_out` (pre-LN); final sum uses `l_out`, `m2`, `x` | data flow |
| D5 | Fig. 2 caption: block size 8, 8 heads, kernel 8, PF=2 | block 4, 4 heads, kernel 8, `proj_factor=1.0` (the "×2" is the x/z split). Table 4 parameter counts match 8/8 (12/12), not 4/4 — see §8, H-17 | hyper-params |
| D6 | no dropout values given | 0.4 hard-coded (×2); `--dropout 0.1` unused | regularisation |
| D7 | `--ratio 0.25`, `--inplanes`, `--channels` in scripts | ignored; `ratio=0.5`, `inplanes=8` hard-coded | hyper-params |
| D8 | Eq. (4)(6)(9)(10) | stabilised log-space form, `1/√DH`, SiLU gate, sigmoid forget | equations |
| D9 | Table 1: ETTm frequency 5 min | ETTm is 15 min (authors' own script comment) | doc error |
| D10 | Electricity "22 records per day" (script comment) | standard file is hourly (24/day) — unverified until data inspected | window choice |
| D11 | Sec. 4.3 "AECCM significantly enhances accuracy" | Table 6: variant without AECCM is better/equal on ETTm2 (192/336/720) | claim strength |
| D12 | "best on all seven datasets" | Table 2/3: PRformer better on Traffic (all H) and Electricity (all H, both metrics) | claim strength |
| D13 | Table 2 baselines at look-back 96 vs mLANet at 720/660 | unequal protocol; only PRformer/P-sLSTM use long windows | fairness |
