# Decisions log and remaining open questions

Status: analysis phase **approved** by the user. The decisions below are binding. IDs match the ASSUMPTION tags used in the other documents.

## A. Decisions (approved)

| ID | Decision | Consequence |
|---|---|---|
| Q1 / A-1 | **Dual-track.** Primary deliverable = independent re-implementation of the *released code's behaviour*. Secondary = paper-intended/logically improved variants as optional ablations. | `ARCHITECTURE.md §0` taxonomy. We never call the primary model "paper-faithful" where paper and code disagree; every discrepancy is listed (D1–D13 + H-17). |
| Q2 | Compute: CPU for development/debug/unit tests; cloud NVIDIA GPU for full experiments (Electricity, Traffic in particular). First experiment is **ETTh1, H=96, small local smoke test**, then cloud. No full-scale training on the AMD integrated GPU. | `IMPLEMENTATION_PLAN.md §7` |
| Q3 / A-7 | Datasets under `data/`, **never in Git**; each dataset documented (source, filename, preprocessing, split). Official split boundaries only, verified to have no leakage. | `data/DATASETS.md` to be written with the loader; split tests |
| Q4 / A-9 | Primary seed **2023**. ETTh1 repeated with **2024** and **2025**. One directory per run; mean ± std when all three exist. **±0.005** vs the paper is a *comparison target*, not an unconditional pass/fail; larger gaps are investigated and documented. PRformer-style control: optional, only after the primary reproduction works. | `IMPLEMENTATION_PLAN.md §8` |
| Q5 / Q12 | Read the xLSTM paper **before** implementing the mLSTM (done, see below). Derive the module from the mathematics, not from the authors' source. Validate against the *behaviour* of the released mLANet code: recurrence over the variate axis, matrix-memory update, stabilisation, gate calculation, shared-module use. Document every difference between maths and released code. | `IMPLEMENTATION_PLAN.md §6` |
| Q6 / A-17 | The 1.620 M (hand count) vs 1.64 M (paper) discrepancy **stays recorded as unresolved**. Investigate, but do not alter the architecture to force a match. | Candidate explanation H-17 recorded (8 heads / block 8). Not adopted for the primary model. |
| Q7 | Documentation must state the contract before code is written; distinguish paper / released code / primary / optional alternative; update this file and `ARCHITECTURE.md`. | Done in this revision. |

### Resolved by earlier defaults now confirmed by the above
A-1 (shared mLSTM = primary), A-2 (variate axis), A-3 (AECCM flat reshape), A-4 (released wiring), A-5 (repo hyper-parameters incl. dropout 0.4, AECCM ratio 0.5, heads/block 4/4), A-6 (Traffic inner-dim rounding to 896) — all as "primary reproduction = released-code behaviour". The paper-leaning alternatives are the optional ablations A1–A4 (`ARCHITECTURE.md §0`).

### xLSTM paper read (Q12) — what it changed
Read §2.3 (Eqs. 18–27) and Appendix A.3 (parallel stabilised form, Eqs. 71–86). Findings:
- The released code's parallel cell is exactly xLSTM Eqs. 79–86. The paper's `max{|·|, 1}` (Eq. 21) is the unstabilised form; the code's `exp(−m)` floor is the stabilised equivalent (Eq. 84). Not a discrepancy.
- The code's gate pre-activations are per-head scalars computed from `[q;k;v]` rather than `wᵀx` (Eq. 25–26) — a discrepancy between the equations and the released implementation; primary follows the code.
- Output gate in code is SiLU(z) from the up-projection block (xLSTM Fig. 3), whereas the equation list says `σ(W_o x)`.

## A2. Second approval round (M1 start) — all items below are decided

| Item | Decision |
|---|---|
| Oracle execution | Approved **under strict isolation only** (scratch env, CPU, fixed seeds/inputs, inference only, inspect entry point and deps first, no training scripts, network off if possible, outputs as fixtures); otherwise static validation only. Scheduled for M6. |
| Cloud | Kaggle free GPU first, Colab free fallback, **budget $0**, nothing paid. Runbook: `docs/CLOUD_RUNBOOK.md`. |
| ETT data | Copied from the **original** ETDataset repository (licence verified separately: CC BY-ND 4.0, attribute Informer paper, no redistribution, no modification of files). Weather/Electricity/Traffic: manual download by the user. Datasets never committed. |
| Tooling | pytest + pinned requirements added; `app/` untouched. |
| 8/8 experiment | Approved as a separate `optional_experiment` run on ETTh1-96; 4/4 stays primary; no silent architecture change. |
| Labelling | All results carry one of: static analysis, runtime validation, primary reproduction, optional experiment. No "paper-level reproduction" claim until the experiments are completed. |

## B. Items that were open (kept for traceability; B1, B2, B3, B4, B6 are now decided above)

1. ★ **Oracle execution permission (for Q5 validation).** Validating "against the actual behaviour of the released code" is only possible by *running* it (a read-only analysis cannot give numerical ground truth). The earlier attempt to execute the downloaded repo was blocked by the permission classifier. Proposal: run it **once, offline-style, in an isolated scratch venv**, only the model (`model/mLAN.py` + `layers/`), on CPU, with fixed seeds and random inputs, saving the outputs/weights as `.npy` fixtures; no training scripts, no network at run time, no writes outside the scratch folder. Do you authorise this? If not, validation relies on static derivation only (weaker), and the parameter and shape claims stay "hand-computed".
2. ★ **Cloud GPU choice and budget** (Colab / Kaggle / paid provider / your own). Needed before M7 (full runs). I will not rent or pay for anything.
3. **Dataset download.** ETT CSVs: may I copy them from the PRformer repo (Apache-2.0, bundled) into `data/ETT-small/`? Weather/Electricity/Traffic: you download from the Google-Drive links (README of authors / iTransformer collection) into `data/` — or tell me another source.
4. **Pins and scaffold.** Allowed to (a) add `pytest` and `einops`-free pinned requirements (torch version to be agreed; local Python is 3.13), (b) leave `app/` untouched? (default: yes to both.)
5. **PRformer-style control** — deferred until the primary model is validated (your decision); this file will record the go/no-go then.
6. **A4 (8 heads / block 8) run.** Permission to include an 8/8 ETTh1-96 run (same seed 2023) next to the 4/4 primary, to test hypothesis H-17? (default: yes, it is cheap.)

## C. Residual unknowns (documented, no action needed)
- Whether the repository snapshot equals the code behind the paper's tables (H-17 suggests at least Table 4 used a different heads/block setting).
- Whether the Electricity file really has 22 records per day (check after download).
- Column order and `OT`-last for Weather/Electricity/Traffic (check after download; the variate-causal mLSTM depends on it).
