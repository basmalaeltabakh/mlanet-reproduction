# Results and deviations (living document)

Standardised scale. Paper numbers are Table 3 of Jiang et al., Knowledge-Based Systems 325 (2025) 113971 (look-back 720).
The full generated table is in `RESULTS_TABLE.md` (`python scripts/aggregate.py --out docs/RESULTS_TABLE.md`).
Nothing here is a claim of paper-level reproduction; that needs the complete experiment set (M8–M9) first.

## M7: ETTh1, horizon 96, seed 2023 (Kaggle GPU, torch 2.11.0+cu130)

| Run | Evidence label | Params | Test MSE | Test MAE | Δ MSE vs 0.350 | Δ MAE vs 0.380 | Best epoch / run epochs |
|---|---|---|---|---|---|---|---|
| released-code behaviour, 4 heads / block 4 | primary_reproduction | 1,620,468 | 0.3557 | 0.3813 | +0.0057 | +0.0013 | 39 / 89 |
| 8 heads / block 8 | optional_experiment | 1,638,908 | 0.3554 | 0.3810 | +0.0054 | +0.0010 | 39 / 89 |

Observations (single seed, so no variance estimate yet):
- MAE is inside the ±0.005 initial target; MSE exceeds it by about 0.0007. Seeds 2024/2025 (M8) are needed before reading anything into it.
- The 8/8 variant has 1,638,908 parameters, i.e. 1.64M as in the paper. This supports H-17 (see ARCHITECTURE.md §8) but does not prove it.
  The 4/4 vs 8/8 accuracy difference (0.0003 MSE) is far below what one seed can resolve. 4/4 stays primary.
- No hyperparameter was tuned on test data. Early stopping used validation MAE only.

## M8: ETTh1, all horizons, seeds 2023 / 2024 / 2025 (Kaggle GPU, primary_reproduction, 4/4 heads)

Mean ± sample std (n = 3) against the paper's Table 3. Full generated table: `RESULTS_TABLE.md`.

| H | Test MSE | Test MAE | Paper | Δ MSE | Δ MAE | within ±0.005 (both) |
|---|---|---|---|---|---|---|
| 96 | 0.3535 ± 0.0022 | 0.3813 ± 0.0008 | 0.350 / 0.380 | +0.0035 | +0.0013 | yes |
| 192 | 0.3951 ± 0.0013 | 0.4091 ± 0.0016 | 0.392 / 0.407 | +0.0031 | +0.0021 | yes |
| 336 | 0.4289 ± 0.0043 | 0.4318 ± 0.0029 | 0.424 / 0.428 | +0.0049 | +0.0038 | yes (just) |
| 720 | 0.4596 ± 0.0141 | 0.4743 ± 0.0129 | 0.446 / 0.464 | +0.0136 | +0.0103 | no |

Per-seed values (MSE / MAE; best epoch of run epochs):

| H | seed 2023 | seed 2024 | seed 2025 |
|---|---|---|---|
| 96 | 0.3557 / 0.3813 (39/89) | 0.3512 / 0.3805 (129/179) | 0.3535 / 0.3821 (32/82) |
| 192 | 0.3958 / 0.4087 (13/63) | 0.3936 / 0.4078 (23/73) | 0.3959 / 0.4109 (15/65) |
| 336 | 0.4338 / 0.4348 (5/55) | 0.4263 / 0.4290 (20/70) | 0.4265 / 0.4317 (10/60) |
| 720 | 0.4489 / 0.4641 (25/75) | 0.4544 / 0.4699 (46/96) | 0.4756 / 0.4888 (14/64) |

Reading (no tuning on test data was done; the numbers below are descriptive):
- H = 96, 192: within the ±0.005 initial target, and the paper value lies roughly within 1.5 std of our mean for H = 96.
- H = 336: both metrics are inside the target on the mean, but MSE is at the edge (+0.0049) and seed 2023 alone is +0.0098 above the paper.
- H = 720: the seed spread is large (MSE 0.449 to 0.476, std 0.014) and the mean is +0.0136 / +0.0103 above the paper. Seed 2023 alone (0.4489 / 0.4641) is close to the paper's 0.446 / 0.464,
  but we do not select a seed because it agrees with the paper; the mean over the three pre-declared seeds is the reported number.
  The paper does not state how many seeds its numbers average, so a single-run paper value is not directly comparable to a 3-seed mean.
- Best epochs vary a lot (5 to 129). With early stopping on a noisy validation curve and a patience of 50, the selected checkpoint is itself a source of variance, most visibly at H = 720.
- Status: ETTh1 is reproduced to within ±0.005 for H = 96, 192, 336 under the released-code configuration; H = 720 is not, and the cause is not yet identified.
  This is not a claim of paper-level reproduction for the whole paper.

Hypotheses for H = 720, none tested yet: (a) the authors' reported number is a single favourable run or selected differently; (b) a difference in checkpoint selection or evaluation protocol (the release also reloads the best-validation checkpoint and evaluates test once, with batch size 1; its per-epoch test evaluation is logging only, so this is unlikely to explain the gap, and ours uses a larger eval batch with no change in the metric);
(c) GPU non-determinism and the shared mLSTM's sensitivity at long horizons. These can be tested by more seeds (cheap, about 7 min per run) and by logging test at every epoch as a diagnostic only, never for selection.

## Deviations from the authors' training script (all deliberate, documented)
- Test is evaluated once, on the best-validation checkpoint (the release evaluates test every epoch with batch 1).
- GPU runs are not bitwise deterministic. A run resumed from `last.pt` on GPU will not match an uninterrupted run bit for bit.
  The unit tests are forced onto CPU (`tests/conftest.py`) for that reason.
- `git.commit` is `unknown` in cloud runs (the bundle has no `.git`); `config_sha256` identifies the configuration.

## Open
- M9: other datasets (data present and checked: Weather, Electricity, Traffic, ETTh2, ETTm1, ETTm2). M6: oracle comparison with the authors' model.
