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

## Deviations from the authors' training script (all deliberate, documented)
- Test is evaluated once, on the best-validation checkpoint (the release evaluates test every epoch with batch 1).
- GPU runs are not bitwise deterministic. A run resumed from `last.pt` on GPU will not match an uninterrupted run bit for bit.
  The unit tests are forced onto CPU (`tests/conftest.py`) for that reason.
- `git.commit` is `unknown` in cloud runs (the bundle has no `.git`); `config_sha256` identifies the configuration.

## Open
- M8: ETTh1 all horizons × seeds 2023/2024/2025. M9: other datasets. M6: oracle comparison with the authors' model.
