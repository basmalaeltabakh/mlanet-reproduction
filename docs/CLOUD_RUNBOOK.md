# Cloud GPU runbook — Kaggle (first choice), Google Colab free (fallback)

**Budget: $0.** Use only the free tiers. Never enable paid compute, subscriptions, Colab Pro, or Kaggle/Google billing. If a free quota runs out, stop and wait for it to reset or move to the other free option.

Status of this document: **used in practice** for the ETT runs on Kaggle (free GPU, 2026-12). Platform quotas and limits below were still not verified against the platform; check them before relying on them.

## 0. What a cloud run must satisfy (requirements on our code, to be built in M5)
- `scripts/run.py --config configs/<name>.yaml --seed <s> --out runs/` is the only entry point.
- **Resumable**: write `last.pt` (model, optimiser, epoch, RNG state, early-stopping state) after every epoch and `best.pt` on validation improvement; `--resume` continues from `last.pt`. Free sessions are time-limited and can be killed.
- Per-run directory `runs/<dataset>_H<h>_seed<s>/` containing `config.yaml`, `log.csv`, `metrics.json`, environment info (torch/CUDA version, GPU name, peak memory, wall time).
- Runs are independent and short enough to finish inside one session; schedule by cost (ETTh1 → ETTh2 → ETTm → Weather → Electricity → Traffic).
- No dataset or checkpoint is committed to Git.

## 1. Kaggle (first option) — step by step (prepared; the GPU path itself is untested until your first session)

Prepared artefacts (all generated locally, none committed): `dist/mlanet-code.zip` (code + tests + configs, **no data**), `notebooks/kaggle_mlanet.ipynb`.
Regenerate after any code change: `python scripts/make_cloud_bundle.py` and `python scripts/make_kaggle_notebook.py`.

1. **Account**: free Kaggle account; GPU use may require phone verification.
2. **Dataset `mlanet-code`** (private): kaggle.com -> Datasets -> New Dataset -> upload `dist/mlanet-code.zip` (Kaggle extracts it). Visibility **Private**.
3. **Dataset `mlanet-data`** (private): upload the folder `data/ETT-small/` (the four ETT CSVs). Private only: ETT is CC BY-ND 4.0 (attribute Zhou et al., Informer, AAAI 2021) and must not be republished. Weather/Electricity/Traffic are not needed for the first runs.
4. **Notebook**: Create -> New Notebook -> File -> Import Notebook -> `notebooks/kaggle_mlanet.ipynb`. Add Data -> attach `mlanet-code` and `mlanet-data`.
5. **Settings**: Accelerator = **GPU (T4 or P100; do not pick TPU)**, Internet = **Off**, Persistence as you like.
6. **Run all cells in order.** What each does:
   - cell 1: prints Python/torch/GPU; stops if no GPU.
   - cell 2: finds the attached datasets, copies code + CSVs to `/kaggle/working/mlanet`.
   - cell 3: `check_data.py` + the full pytest suite (~1 min). If `pytest` is missing and Internet is off, comment this line out and say so in your report.
   - cell 4: **GPU smoke test** (`--smoke`, labelled `smoke_test`). If this fails, stop and send me the traceback; do not start the long run.
   - cell 5: the real jobs. Default `JOB_SET=m7` = ETTh1-96 seed 2023 primary (4 heads / block 4) **and** the optional 8-heads/block-8 run (`h8b8`, label `optional_experiment`). Other sets: `etth1_all` (12 runs, seed-major), `ett_rest`. Change it by editing the line `JOB_SET = os.environ.get("MLANET_JOB_SET", "m7")` in the first code cell (replace `"m7"`, e.g. by `"etth1_all"`).
   - cell 6: prints one line per finished run and builds `/kaggle/working/mlanet_runs.zip`.
7. **Getting results back**: *Save Version -> Save & Run All (Commit)* keeps `/kaggle/working`; or download `mlanet_runs.zip` from the Output tab. Unzip into the local `runs/` and send me the folder (or just the `metrics.json` files).
8. **Continuing in a new session**: the queue skips finished runs and resumes unfinished ones. To resume, add the previous notebook output as input (rename/keep a folder `runs/` inside a dataset whose name starts with `mlanet-runs`) and run again.
9. **Free-tier facts to check on the platform (not verified by us)**: weekly GPU quota, per-session limit (`MAX_HOURS` defaults to 8 h; lower it if your session limit is shorter), GPU model and memory.
10. **Expected cost of M7** (estimate): unknown on GPU; on this laptop CPU one training epoch is ~65 s. The notebook prints per-epoch times, so you will see the real number in the first minutes.

## 2. Google Colab free (fallback)
1. Runtime → Change runtime type → GPU (free T4, availability not guaranteed).
2. Mount Google Drive (`from google.colab import drive`) and keep `mlanet/` code, `data/` and `runs/` there so a disconnect loses nothing; run with `--resume`.
3. Same cell sequence as Kaggle; set `--out /content/drive/MyDrive/mlanet/runs`.
4. Free Colab disconnects on idle and after a fixed maximum session length; never rely on a single long run.

## 3. What gets reported from the cloud
Each run's `metrics.json` is labelled `"evidence": "primary_reproduction"` or `"optional_experiment"` (A1–A4, 8/8). Results are never described as paper-level reproduction until the relevant experiments have actually completed and been aggregated (`scripts/aggregate.py`).

## 4. Checklist before every session
- [ ] GPU visible (`nvidia-smi`), pinned torch import works, `pytest -q` green.
- [ ] `check_data.py` passes for the datasets about to be used.
- [ ] Output directory is persistent (Kaggle working dir committed / Drive).
- [ ] No paid add-ons enabled.

## Job sets (set `JOB_SET` in the first notebook cell; comma-separated lists run one after the other)

| Job set | Runs | Purpose | Time (estimate from measured speed, not a measurement) |
|---|---|---|---|
| `m7` | ETTh1-96 primary + 8/8 | first result | done |
| `etth1_all` | ETTh1, 4 horizons x 3 seeds | M8 | done |
| `ett_rest` | ETTh2, ETTm1, ETTm2, seed 2023 | M9a | done |
| `h8b8_rest` | 8 heads / block 8 on ETTh1 192, 336, 720 | optional experiment | about 5 min per run |
| `weather` | Weather, 4 horizons (needs `weather.csv` attached) | M9b | roughly 10 to 30 min per run |
| `etth2_seeds` | ETTh2, seeds 2024 and 2025, 4 horizons | variance estimate | about 4 min per run |
| `electricity_96`, `traffic_96` | one 96-horizon probe each (needs the CSV attached) | measure time and GPU memory before a full set | unknown until measured |
| `electricity`, `traffic` | 4 horizons each | M9d | unknown until the probe has run |

Weather, Electricity and Traffic paper values (Table 2) are in `src/paper_results.py`, so the queue prints gaps for them too.
Attach the CSV as a private Dataset (any name): the notebook looks for `weather.csv`, `electricity.csv` and `traffic.csv` under `/kaggle/input`.
