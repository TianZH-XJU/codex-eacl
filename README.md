# When Evolutionary Routing Fails

Code and frozen artifacts for the EACL 2027 SRW paper **“When Evolutionary Routing Fails: Action Complementarity and Utility Prediction in Structured Decision Models.”**

The project studies whether the probability returned by a frozen structured decision model (Laya 0.4.16 and Vela 2.0 0.3B) can decide when a second typed action is worth buying. It covers CodeXGLUE defect detection, FinDVer financial claim verification, and ProcessBench reasoning-error localisation, and compares GA, ES, NSGA-II, a budget-matched 22-point grid, exact band enumeration, and fixed one-call/two-call policies.

The headline result is a dissociation: per-row repair opportunities exist, but net complementarity is sparse and unstable, and a first-call probability does not reliably order the signed value of the second action. Exact enumeration rules out “the optimiser missed it” for the band-policy class; calibration cannot supply the missing ranking signal.

**Anonymous code and data:** <https://anonymous.4open.science/r/codex-eacl-8E1E/>

---

## One-click use

### Compare the committed results with the paper

```powershell
.\.venv\Scripts\python.exe scripts\verify_results.py
```

or, without activating the environment:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\reproduce_all.ps1 -VerifyOnly
```

This reads the committed JSON artifacts and checks the headline numbers used in the paper: 132 comparison records, 31 inferential macro-F1 tests, 0/40 GA intervals excluding zero, 1,831 exact candidates, the +6.48 LSA interval, the +6.88 hidden-state refit, 0/3 dual-head acceptance, 3/4 calibration improvements, and ProcessBench AURC. It prints `13/13 checks passed` and exits non-zero on any mismatch.

### Verify, test, and rebuild the English PDF

```powershell
powershell -ExecutionPolicy Bypass -File scripts\reproduce_all.ps1
```

This runs the verifier, `pytest tests -q`, rebuilds `paper/acl/main.pdf` and `paper/acl/main_camera.pdf`, and runs `aclpubcheck` on the camera PDF. Use `-SkipTests` or `-SkipPaper` to shorten the run.

---

## Repository map

```text
.
├─ archive/ai_docs/          AI-assisted project notes and paper drafts.
│  ├─ docs/                  Project plans, protocols and audit notes.
│  ├─ paper/                 Markdown paper drafts and figure prompt.
│  └─ results/               Markdown result notes retained for provenance.
├─ configs/                  Experiment, task, model and evolution configuration.
│  └─ v4/                    Frozen v4/v4.1 protocol, model pins, EA settings.
├─ data/raw/                 Downloaded datasets (ignored by Git; not committed).
├─ external/                 Upstream Laya / ProcessBench / FinDVer checkouts (ignored).
├─ models/vela/              Local Vela 2.0 0.3B model card and license notes.
├─ paper/
│  ├─ acl/                   English LaTeX source, tables, figures, compiled PDFs.
│  └─ acl_zh/                Chinese review version (not part of the English submission).
├─ reports/v4/               Generated report material for the v4 experiments.
├─ results/
│  ├─ v4/                    v4 caches, search logs and diagnostics.
│  ├─ v4_1/                  Main v4.1 artifacts.
│  │  ├─ final/              Headline JSON results used by the paper.
│  │  ├─ evolution/          Search caches and per-seed evolution logs.
│  │  ├─ features/           Laya/Vela hidden-state extraction manifests.
│  │  ├─ locked_test/        One-shot locked-test records (not reused).
│  │  ├─ manifests/          Provenance, checksums and metric index.
│  │  ├─ native/             Native single-action summaries.
│  │  └─ revision/           Revision smoke and supplementary runs.
│  ├─ splits/                Dataset split manifests.
│  └─ environment/           Environment snapshots.
├─ scripts/                  Data prep, cache builders, experiments, analyses, tables, figures.
├─ src/
│  ├─ evolution/             Genomes, fitness, GA, ES, NSGA-II, random search, policies.
│  ├─ models/                Laya/Vela adapters and registry.
│  └─ tasks/                 Code, finance, math and intent task adapters.
├─ tests/                    245 fast unit/integration tests.
├─ environment.txt           Exact Python, OS, package and git revision snapshot.
├─ requirements-cpu.txt      CPU-only Python dependencies.
├─ LICENSE                   MIT license for project code.
└─ README.md                 This file.
```

### What each folder is for

- **`archive/ai_docs/`** — AI-assisted Markdown notes kept for provenance: `AGENTS.md`, `STATUS.md`, revision task lists, mentor-response notes, the Chinese plain-language paper, project plans, and paper drafts.
- **`configs/`** — configuration only. `configs/v4/models.yaml` pins Laya source/checkpoint and Vela revisions; `configs/v4/protocol.yaml` and `protocol_v4_1.yaml` define pools, budgets, seeds and metrics; `configs/evolution.yaml` holds the older controller settings.
- **`data/raw/`** — dataset downloads. Ignored by Git because the files are large and governed by their own licenses. `scripts/download_datasets.py` records the pinned revisions.
- **`external/`** — upstream checkouts used for label mapping and model loading. Ignored by Git; recreate with the commands in the setup section.
- **`models/vela/`** — the local Vela model card, license, evaluation and usage notes. Model weights are not committed.
- **`paper/acl/`** — the submission source. `main.tex` selects review or camera mode; `sec_*.tex` are the six sections; `tables/` and `figures/` are generated from JSON; `main.pdf` is the anonymous review build and `main_camera.pdf` is the camera build used by `aclpubcheck`.
- **`paper/acl_zh/`** — Chinese review mirror. It is not the EACL submission file.
- **`reports/v4/`** — generated report material for the v4 experiments. Small summaries only.
- **`results/v4/`** — v4 caches, evolutionary logs, native baselines, transfer and fault-map outputs. Large raw caches are local; small summaries are committed.
- **`results/v4_1/final/`** — the canonical result files behind the paper. If you only want to inspect or verify claims, start here.
- **`results/v4_1/evolution/`** — replay caches and per-seed search logs used by the final analyses.
- **`results/v4_1/features/`** — provenance for Laya and Vela hidden-state extraction, including truncation and memory manifests.
- **`results/v4_1/manifests/`** — provenance index: repository SHA, timestamps, input paths and derived-result checksums.
- **`results/splits/`** — frozen train/dev/confirm split manifests and group assignments. These are the reference for leakage checks.
- **`scripts/`** — the executable surface. Data preparation (`prepare_*`, `make_*_split`), cache building (`build_*_cache`), search (`run_policy_evolution.py`, `run_nsga2.py`, `run_controller_baselines.py`), analyses (`analyze_*.py`), table/figure generation (`make_paper_tables.py`, `plot_paper_figures.py`), verification (`verify_results.py`) and paper checks (`run_aclpubcheck.py`).
- **`src/`** — library code. `src/evolution/` contains the genome, cached fitness, GA, ES, NSGA-II, random search and band/selective policies. `src/models/` contains the Laya and Vela adapters. `src/tasks/` contains the task adapters and group definitions.
- **`tests/`** — fast CPU tests. They cover cache builders, group splits, evolution, calibration, feature increments, revision statistics, table generation and protocol guards.
- **`environment.txt`** — machine-readable environment snapshot: OS, Python, CPU count, git SHA and full `pip freeze`.
- **`requirements-cpu.txt`** — install list for CPU-only runs.

---

## Environment

The committed results were produced on a Windows machine with CPU-only PyTorch, two PyTorch threads, one model resident at a time, and a peak memory budget below 3.5 GB. The exact snapshot is in [`environment.txt`](environment.txt).

```text
OS: Windows 11
Python: 3.12.12
PyTorch: CPU build (see environment.txt)
Threads: 2
Models: Laya 0.4.16 (source b9fe351, checkpoint 7b928d8), Vela 2.0 0.3B (revision d6f03aa)
```

Create the environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe scripts\check_environment.py --output results\environment\check.json
```

If you use a different machine, regenerate `environment.txt` and record the new values; do not silently reuse the committed one.

---

## Data and models

Model weights, raw datasets and large replay caches are intentionally not committed. The committed JSON artifacts are sufficient to verify the paper and rebuild the tables, figures and PDFs; a full re-run additionally needs the frozen models and caches.

Datasets:

```powershell
.\.venv\Scripts\python.exe scripts\download_datasets.py --output-dir data\raw
```

Laya:

```powershell
git clone https://github.com/NandhaKishorM/laya.git external\laya
git -C external\laya checkout b9fe351
.\.venv\Scripts\python.exe -m pip install -e external\laya
```

Vela weights live under `models/vela/` or the Hugging Face cache; the pinned revision is `d6f03aa`. The model card and license notes are in `models/vela/`.

---

## Full reproduction

The pipeline is deliberately split into offline stages so that model calls are made once and every later step replays an immutable cache.

### 1. Prepare splits and caches

```powershell
.\.venv\Scripts\python.exe scripts\make_split_manifest.py
.\.venv\Scripts\python.exe scripts\make_codexglue_split.py
.\.venv\Scripts\python.exe scripts\make_findver_split.py
.\.venv\Scripts\python.exe scripts\make_processbench_split.py
.\.venv\Scripts\python.exe scripts\build_binary_cache.py
.\.venv\Scripts\python.exe scripts\build_processbench_cache.py
```

This creates the frozen train/dev/confirm pools and the per-row `noul_p`, `switch_correct`, `switch_choice` and gold fields. Group-aware splits prevent function, report or problem leakage.

### 2. Run search

```powershell
.\.venv\Scripts\python.exe scripts\run_policy_evolution.py
.\.venv\Scripts\python.exe scripts\run_nsga2.py
.\.venv\Scripts\python.exe scripts\run_controller_baselines.py
```

The main comparison uses 24 unique genome evaluations, seeds 17/23/41 (extended to 59/73), a budget-matched 22-point grid, and exact enumeration of 1,831 band candidates per cell. The exact enumeration is not budget-matched; it establishes the best policy inside the band class.

### 3. Run analyses

```powershell
.\.venv\Scripts\python.exe scripts\analyze_revision_stats.py
.\.venv\Scripts\python.exe scripts\analyze_action_complementarity.py
.\.venv\Scripts\python.exe scripts\analyze_signed_utility.py
.\.venv\Scripts\python.exe scripts\analyze_feature_incremental.py
.\.venv\Scripts\python.exe scripts\analyze_a5b_sensitivity.py
.\.venv\Scripts\python.exe scripts\analyze_calibration.py
.\.venv\Scripts\python.exe scripts\analyze_processbench_selective.py
.\.venv\Scripts\python.exe scripts\analyze_transfer_heldout.py
```

Outputs land in `results/v4_1/final/`. The main files used by the paper are:

| File | What it contains |
|---|---|
| `revision_stats.json` | 132 comparison records, 120 policy rows, 31 macro-F1 inferential tests, Holm decisions |
| `signed_utility.json` | Probability-only signed-value predictor, per-cell OOF Spearman, repair AUROC, confirm utility |
| `feature_incremental.json` | Structural/LSA/hidden-state feature sweep over the probability baseline |
| `a5b_sensitivity.json` | Exact sign-flip, Laya truncation refit, dual-head acceptance |
| `calibration.json` | ECE/Brier before and after temperature scaling, repair AUROC |
| `exhaustive_band.json` | Exact band enumeration, 1,831 candidates per cell |
| `processbench_selective.json` | Coverage, selective accuracy and AURC on ProcessBench |
| `choice_only_baseline.json` | One-call CHOICE-only baseline and cost accounting |

### 4. Rebuild tables, figures and PDF

```powershell
.\.venv\Scripts\python.exe scripts\make_paper_tables.py
.\.venv\Scripts\python.exe scripts\plot_paper_figures.py
powershell -ExecutionPolicy Bypass -File scripts\reproduce_all.ps1 -SkipTests
```

The English review PDF is `paper/acl/main.pdf`; the camera PDF is `paper/acl/main_camera.pdf`. The camera PDF is the one to run through `aclpubcheck`.

### 5. Verify before submission

```powershell
.\.venv\Scripts\python.exe scripts\verify_results.py
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe scripts\run_aclpubcheck.py paper\acl\main_camera.pdf --paper_type long --output_dir paper\acl
```

Expected: `13/13 checks passed`, `245 passed`, and `All Clear!`.

---

## Reading the results

- **Complementarity is not net complementarity.** CodeXGLUE/Laya has 14 repairs out of 27 NOUL errors, but 15 harmful switches out of 33 correct answers, so the training pool loses one row. The oracle headroom is not deployable.
- **The first probability does not order the second action.** Out-of-fold rank correlations are near zero, and probability-only cost-adjusted utility is non-positive in all four cells.
- **Search is not the bottleneck inside the band class.** Exact enumeration covers every candidate; the remaining failure is transfer and representation, not optimiser effort.
- **Calibration is the wrong control.** Temperature scaling improves ECE in three of four cells but cannot change the reachable band policy class or the ranking of repairable rows.
- **One-call CHOICE is the fair comparator.** CHOICE does not consume the NOUL answer, so it costs one call; the two-call fixed switch pays for a redundant first call.

These are the claims to keep when editing the abstract, introduction or conclusion. The archived documents are kept for provenance; the JSON and `paper/acl/` are authoritative.

---

## Archive

`archive/ai_docs/` contains AI-assisted planning, status, review-response and draft Markdown files:

- `AGENTS.md`, `STATUS.md`, `REVISION_TASKS.md`, `REVISION_PROTOCOL*.md`, `REVISION_STATUS_2026-12-08.md`
- `MENTOR_FEEDBACK_RESPONSE.md`, `PAPER_ZH_PLAIN.md`, `final-plan.md`, `MULTIDOMAIN_RESEARCH_PLAN.md`
- `docs/` (project plans and protocols)
- `paper/main.md`, `paper/appendix.md`, `paper/ARCHITECTURE_PROMPT.md`
- `results/` (Markdown result notes)

They are useful for provenance and for tracing how the paper was assembled. If a number conflicts with the current JSON or `paper/acl/`, the JSON and `paper/acl/` win.

---

## License and data terms

Project code is released under the MIT License. Dataset and model terms remain governed by their own licenses; see `models/vela/` and the upstream dataset pages. Do not commit downloaded weights, raw datasets or large caches.
