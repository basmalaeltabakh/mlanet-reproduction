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

## M9a: ETTh2, ETTm1, ETTm2, seed 2023 only (Kaggle GPU, primary_reproduction)

One seed per cell, so no variance estimate; a single run is compared with the paper's single reported number. Full table: `RESULTS_TABLE.md`.

| Dataset | H | Test MSE | Test MAE | Paper | Δ MSE | Δ MAE | within ±0.005 |
|---|---|---|---|---|---|---|---|
| ETTh2 | 96 | 0.2652 | 0.3244 | 0.266 / 0.325 | -0.0008 | -0.0006 | yes |
| ETTh2 | 192 | 0.3300 | 0.3686 | 0.333 / 0.371 | -0.0030 | -0.0024 | yes |
| ETTh2 | 336 | 0.3710 | 0.4022 | 0.363 / 0.396 | +0.0080 | +0.0062 | no |
| ETTh2 | 720 | 0.3916 | 0.4257 | 0.392 / 0.427 | -0.0004 | -0.0013 | yes |
| ETTm1 | 96 | 0.2724 | 0.3248 | 0.280 / 0.331 | -0.0076 | -0.0062 | no |
| ETTm1 | 192 | 0.3136 | 0.3512 | 0.321 / 0.357 | -0.0074 | -0.0058 | no |
| ETTm1 | 336 | 0.3460 | 0.3754 | 0.354 / 0.378 | -0.0080 | -0.0026 | no |
| ETTm1 | 720 | 0.4076 | 0.4055 | 0.411 / 0.409 | -0.0034 | -0.0035 | yes |
| ETTm2 | 96 | 0.1544 | 0.2406 | 0.154 / 0.239 | +0.0004 | +0.0016 | yes |
| ETTm2 | 192 | 0.2129 | 0.2819 | 0.210 / 0.280 | +0.0029 | +0.0019 | yes |
| ETTm2 | 336 | 0.2777 | 0.3266 | 0.272 / 0.321 | +0.0057 | +0.0056 | no |
| ETTm2 | 720 | 0.3571 | 0.3802 | 0.352 / 0.375 | +0.0051 | +0.0052 | no |

## Summary over the 16 ETT configurations (seed 2023 only, consistent basis)

- 8 of 16 are within ±0.005 on both metrics. Mean |Δ MSE| = 0.0047, mean |Δ MAE| = 0.0033, largest single gap 0.0098 (ETTh1, H = 336, seed 2023).
- Mean signed Δ MSE = +0.0009: there is no overall bias towards being better or worse than the paper. ETTm1 is consistently better than the paper (3 of 4 horizons by 0.007 to 0.008);
  ETTm2 at H = 336 and 720 is slightly worse (+0.005 to +0.006); ETTh2 at H = 336 is worse (+0.008).
- Using the 3-seed mean for ETTh1 instead (M8), 9 of 16 are within the target.
- Not investigated: the causes of the individual gaps. The paper does not say how many runs its numbers average (Table 2 protocols are also unequal across models), so a single run is not a like-for-like comparison.
  No hyperparameter or checkpoint was selected using test results. Per the pre-agreed rule, gaps above 0.005 are documented here, not tuned away.
- Cost measured on a free Kaggle GPU: ETTh runs about 3.4 to 18 minutes, ETTm runs about 31 to 34 minutes, peak GPU memory about 0.82 GB (ETTh) and 3.8 GB (ETTm).

## Not done (stated explicitly)
- Electricity and Traffic (data checked locally, not run: memory and time unmeasured on the free tier).
- Weather (job set `weather` prepared; paper values for Weather not recorded in this repo, so no delta is computed).
- Ablations A1 to A5, the PRformer control, and the isolated oracle comparison with the authors' code (M6).
- Multi-seed runs for ETTh2/ETTm1/ETTm2.

## Deviations from the authors' training script (all deliberate, documented)
- Test is evaluated once, on the best-validation checkpoint (the release evaluates test every epoch with batch 1).
- GPU runs are not bitwise deterministic. A run resumed from `last.pt` on GPU will not match an uninterrupted run bit for bit.
  The unit tests are forced onto CPU (`tests/conftest.py`) for that reason.
- `git.commit` is `unknown` in cloud runs (the bundle has no `.git`); `config_sha256` identifies the configuration.

## Open
- Weather, Electricity, Traffic runs. M6: oracle comparison with the authors' model. M10 ablations.
