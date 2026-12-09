# Execution Status

**Last updated:** 2026-12-08
**Current phase:** EACL 2027 SRW revision planning v2 active (see 2026-12-07/08 sections); revision A0–A6 completed (A6 full run, results analysis and topic audit FIXED); paper revisions B2–B10 and C1–C13 applied (C11 is a light polish pass), English body 8 pages, camera `aclpubcheck` All Clear, Chinese 15 pages; A5-B exploratory sweep (structure, LSA, exact group sign-flip, Laya truncation refit, input hidden states for both models, B5 dual head) completed with 24 comparisons/17 degenerate/one descriptive interval (exact p=0.125) and B5 null/not identifiable; point 7 remains ADDRESSED/PARTIAL; only D2 OpenReview Direct Submission remains (author action); last experimental track: v4 EvoTIDE; v4-A0 audit PASS; v4-A1 native baselines done (math/code/findver/intent, Laya+Vela paired); v4-A2 schema ablation DONE; v4-A3 OFAT FAILED; v4-E2 menu headroom CONFIRMED (3/4 paired CIs) but E2 pilot shows landscape flat within cross-process noise on n=30 (norm no-op, cross-model corr 0.092, both models 0 within-process flips) so E2 GP search BLOCKED pending n≈500 budget (GP-scale Laya ~22.6 h prohibitive); surrogate fitness REJECTED (0.62/0.75/0.85/0.78 < 0.9); distinct-view batching diagnostic done; v4-A4+ ES rerun DONE (6/6 ns); v4-E5 faultmap DONE (15/13/10); conditional NEAT and locked test BLOCKED per gates.
**Research result status:** no repeatable learned-controller or config gain anywhere yet. Intent A1: CLINC150 Laya 0.61 vs Vela 0.57 (diff -0.04 CI [-0.16,+0.08]); BANKING77 Laya 0.44 vs Vela 0.54 (diff +0.10 CI [-0.02,+0.21]); no significant gap, Vela 2.5-4x faster per call. Subset-candidate pilot had inflated Laya CLINC150 to 0.86 (fixed by full-set rerun). E2: TF-IDF menu recall@10 0.94-0.98; menu-restricted Choice beats full Choice (BANKING77 Laya +0.333 [0.2,0.4667]; CLINC150 Laya +0.25 [0.1333,0.3667], Vela +0.217 [0.1,0.3333]); fixed-retrieval effect only, no evolutionary gain claimed.
**Active plan:** `REVISION_TASKS.md` (v2) + `AGENTS.md`; last experimental plan: `docs/BLSC_RESEARCH_PLAN_20261027.md`

## 2026-12-07 revision plan v2 (no experiments run)

Reviewed `REVISION_TASKS.md` against the code and the official EACL 2027 SRW call. Confirmed: confirm was inspected during analysis (`sec_design.tex`); protocol `selection_dev` vs cache/API `search_dev`; `signed_utility.json` contains `Infinity`; B48 probe is code/vela only, 3 seeds, train only, mutation 0.1, dev/confirm null; NSGA-II binary objective is accuracy + negative cost, not macro-F1 + cost.

Plan v2 changes: A0 first, B7 last; A5 narrowed to lightweight text features; A2 22-point grid and A3 1,831-candidate exact band enumeration must share `J = macro-F1 - 0.05(calls/row - 1)`; A1 must recompute the best fixed single action and GA comparisons; A4 conditional after A3; A7/A8 not this round; C13 renamed `MENTOR_FEEDBACK_RESPONSE.md`.

Official EACL 2027 SRW dates verified: mentor feedback 2026-12-05 (passed); direct submission 2026-12-15 (AoE); long paper 8 pages content + unlimited references. No experiments or paper edits were run in this planning step.

## 2026-12-07 revision experiments A0–A5 (cache-only, no model calls)

**A0 frozen.** `REVISION_PROTOCOL.md` + `results/v4_1/revision/protocol.json`. Four cells; confirm is a previously inspected frozen report pool; locked_test not used; 0 model calls.

**Comparator definitions.** This section uses two names strictly: `train_selected_fixed_action` is the pre-specified primary (best 1-call action chosen on search_train and frozen); `heldout_best_fixed_action` is a diagnostic/oracle chosen on the same heldout pool using gold and is not a selection baseline.

**A1 CHOICE-only.** `results/v4_1/final/choice_only_baseline.json`. Four cells × train/dev/confirm; label checks 0 unknown/0 mismatch. Train-selected best fixed single action: code_laya NOUL, code_vela CHOICE, findver_laya NOUL, findver_vela NOUL. Against `train_selected_fixed_action`, GA has positive confirm point estimates in code_laya seed 73 (+0.0065 J; +1 net row/60) and findver_laya seeds 17/23/73 (+0.0694/+0.0251/+0.0274 J); code_vela and findver_vela have none. Against `heldout_best_fixed_action`, only code_laya seed 73 remains positive; findver_laya confirm’s heldout-best is CHOICE at 0.6071 macro-F1, while GA seeds 17/23/73 score 0.5652/0.5209/0.5232, i.e. −0.0419/−0.0862/−0.0839. The honest rewrite is “no significant gain over the better fixed action”, not “GA now beats it”. A6 confirms 0 macro-F1 Holm rejections; code_laya s73 J CI includes zero. Many GA seeds are degenerate: 10/20 confirm seed×cell genomes never switch, and 3/20 switch all rows (code_vela), so the old null is partly “the genome is the fixed action”.

**A2 22-point grid.** `results/v4_1/final/grid_22.json`; exactly 22 candidates (21 `l<h` + never), selected on search_train, budget-matched. Against the 1-call `train_selected_fixed_action`, train J is **2 beats, 1 tie, 1 loss** (code_laya +0.0282, code_vela −0.0500, findver_laya +0.0251, findver_vela 0.0000). The old 2-call fixed switch-only comparison is legacy and is not used as a deployment baseline. Heldout: code_laya confirm +0.0379 J and findver_laya confirm +0.0762 vs `train_selected_fixed_action`; code_vela is switch-all and −0.05 J; findver_vela selects never-switch (0.0 J). The code_vela band is unidentifiable because max Noul probability = 0.6217 < 0.8; `n_unique_switch_sets` is 16, not 22.

**A3 exhaustive band.** `results/v4_1/final/exhaustive_band.json`; 1,831 candidates (1,830 intervals + never), selected on search_train, not budget-matched. It beats GA train J in 3 cells + 1 tie, but does not transfer: code_laya confirm switches 0 rows (J = NOUL), findver_laya dev is +0.0138 J vs `train_selected_fixed_action`, and findver_vela confirm is +0.0179 vs `heldout_best_fixed_action` with `n_tied=2` disjoint narrow bands. Against `heldout_best_fixed_action`, A2/A3 exceed it in 3/16 heldout evaluations (largest +0.0379 J, two one-row effects); against `train_selected_fixed_action` the count is 6/16. Signs are split-dependent, not cherry-picked: findver_laya is +0.0138 dev but +0.0162 confirm vs train-selected and −0.0951 confirm vs heldout; findver_vela is −0.0246 dev and +0.0179 confirm vs heldout. The defensible claim is “the band class fits in-sample but does not transfer”, not “no routing signal exists”.

**A4.** Not run. A3 already finds the exact in-sample optimum of the band class, so a 96-budget GA cannot improve within that class; A3 also shows the class does not transfer. Budget is therefore not the binding constraint for this claim.

**A5 lightweight text features.** `results/v4_1/final/utility_text_features.json`; four cells; arms `prob` (control), `text` (length-only), `both` (prob+text); 5,000 paired group-bootstrap reps; status passed. No `both_minus_prob` interval is positive: findver_vela ridge is −2.27 pp [−3.19,−1.25], but this is a **cost-only artifact** — prob switches 5/44 rows and both switches 25/44 with the same net Δ; A6 marks it `same_net_delta/cost_only` and removes it from Holm. All other intervals include zero. Text-only is not uniformly constant: 8/12 confirm policies are exact never/always-switch, 2/12 near-constant, 2/12 non-degenerate (code_vela logreg3 36/60, ridge 30/60). Baselines: findver_laya always-switch is +8.64 pp, above the best A5 arm (+1.48 pp); findver_vela always-switch is −7.27 pp. A5 net is mean signed Δ − 0.05·switch rate, **not** the A2/A3 macro-F1 J. Honest claim: no evidence of improvement from five length features × three learners × four cells. A6: 0 A5 Holm rejections; the cost-only row is guarded.

**A6.** `results/v4_1/final/revision_stats.json`; 132 comparisons, 5,000 boots, `status=passed`, `repo_commit=f98a743`. **0 macro-F1 Holm rejections**; **1 negative J-only rejection**: `a1_ga / code_vela / dev / ga_seed 41`, J −0.0751 [−0.1521,−0.0358], p_holm 0.016, with 3.9 of 7.5 pp from extra calls; macro-F1 −0.0360 [−0.1148,0.0]. Minimum macro-F1 p=0.073985; minimum J p=0.0004 (bootstrap floor). Oracle families (`a1_ga_heldout`, `a2/a3_descriptive`) have `m=0`, are descriptive diagnostics only. A5 has 5 inferential / 7 cost-only comparisons, 0 rejections; findver_vela ridge is same-net-delta cost-only. Effective tests: 31 inferential main comparisons over 8 cell/split blocks + 5 A5 confirm comparisons; FinDVer has 16 groups (44 confirm rows); 61/120 main comparisons correctness-identical. `signed_utility.json` Infinity is fixed (`dev_t=null` + flag). `pytest tests/ -q`: **235 passed**.

**A7/A8.** `not_run` this round (descriptive locked-test CHOICE-only; real latency/Jev).

## v4.1 paper wrap-up (2026-11-02)

**Deliverables built.** English ACL review paper at `paper/acl/main.pdf` (10 pages total; main content pages 1-8, references p.9-10; no appendix after references), with six top-level sections and no subsection headings. Chinese review version at `paper/acl_zh/main.pdf` (14 pages, xelatex + ctex, same six sections, translated tables and captions; references p.10-14 and last). Both PDFs compile without undefined references, overfull hboxes or LaTeX errors. The body now carries Figure 1 (pipeline), Figure 2 (headroom) and Tables 1-3 (complementarity, signed utility, ProcessBench selective prediction); the remaining diagnostic figures/tables stay in the repository as supplementary source but are not printed after the references.

**New supplementary analyses (cache-only, no model calls).** `results/v4_1/final/calibration.json` (raw vs temperature-scaled ECE/Brier/NLL/AUROC; T = 6.03/26.0/6.29/5.16; repair AUROC 0.791/0.444/0.336/0.095; routing unchanged or worse after scaling), `seed_extension.json` (5 seeds 17/23/41/59/73; GA vs random 0/60 significant; GA vs fixed 5 significant all FinDVer/Vela train, 0/40 dev+confirm; ES vs fixed 4 significant, one confirm cell code/Laya seed 17 +0.176), `fixed_action_cis.json` (FinDVer/Laya confirm accuracy +0.1364 [0.0204,0.246] significant, macro-F1 +0.111 ns; action ranking flips dev to confirm), and `search_dynamics.json` (neutral mutation 0.68-0.73; train-dev Spearman -0.56/-0.51/+0.44/+0.99; 15/21 runs plateau at generation 0; b48 uniques 22/17/23 of 48).

**Artifacts.** Six vector figures in `paper/acl/figures/` and seven LaTeX tables in `paper/acl/tables/`, all generated from committed JSONs by `scripts/plot_paper_figures.py` and `scripts/make_paper_tables.py`; no hand-copied numbers. `paper/acl/references.bib` has 44 cited entries.

**Typesetting checks.** `aclpubcheck` was installed into `.venv` and run through `scripts/run_aclpubcheck.py`, which monkeypatches pdfplumber's ImageMagick renderer with PyMuPDF (ImageMagick is not installed on this machine). Result on the camera-ready build `paper/acl/main_camera.pdf`: `All Clear!` (0 errors, 0 warnings). The review build keeps line numbers, which aclpubcheck correctly treats as margin text; the camera-ready build is the one that passes.

**Main-agent review pass (2026-11-02).** Writing: removed two overclaims ("never beats random" -> "no significant win"; "vanish" -> "not reproduced"), deleted duplicated synthesis text from Results, and compressed the conclusion so it ends on p.8. Citations: corrected the author lists for Deusser et al. (2026), Guo et al. (2026) and Gao and Wang (2026) after checking arXiv; removed two uncited entries; the paper now cites 47 references. Layout: removed the appendix and moved the headroom figure into the body, so the body ends on p.8, references run p.9-10, and nothing follows the references. The body prints Figure 1 (pipeline), Figure 2 (headroom) and Tables 1-3 (complementarity, signed utility, ProcessBench selective prediction); the remaining diagnostic figures/tables stay in `paper/acl/figures/` and `paper/acl/tables/` as supplementary source. All seven tables were re-generated from JSON with no diff. Architecture figure: the TikZ pipeline remains the publication figure; the image API returned `Images API is not supported for this platform`, so a detailed prompt is saved at `paper/acl/figures/ARCHITECTURE_PROMPT.md`.

**Locked test executed (2026-11-02).** `scripts/prepare_locked_test.py` froze protocol SHA `4283f1be...fd2b3b` before any test call and sampled 60 rows per cell from official test splits (CodeXGLUE `test.txt`, n=60 groups; FinDVer `test.json`, n=60 rows / 14 reports). `scripts/build_locked_test_cache.py` ran Laya and Vela Noul+Choice on the frozen manifests: 480 calls, 0 errors, peak RSS 1.88 GB, CPU-only. `scripts/evaluate_locked_test.py` applied the frozen fixed-Noul, fixed-switch and GA (seeds 17/23/41) policies one-shot. GA versus fixed switch macro-F1 is +0.008 [-0.148,+0.163] (CodeXGLUE/Laya), 0.000 [0.000,0.000] (CodeXGLUE/Vela), 0.000 [-0.046,+0.045] (FinDVer/Laya), and +0.243 [+0.138,+0.318] (FinDVer/Vela). The last gain is over the worse fixed action: fixed switch scores 0.413 macro-F1 vs 0.677 for fixed Noul, while GA stays on Noul (1.00-1.05 calls/row) and does not beat Noul (-0.021 [-0.081,0.000] for seed 17; 0.000 for 23/41). No GA genome beats the better fixed action in any cell. Results: `results/v4_1/locked_test/locked_test_results.json`; raw caches and manifests are in the same directory.

**Post-review completion (2026-11-02).** ProcessBench is now reported as a selective-prediction task: `scripts/analyze_processbench_selective.py` picks top-1 confidence thresholds on `selection_dev` and reports confirm coverage/selective accuracy/AURC. Selective accuracy is 0.133 (Laya, full coverage), 0.100 at 50\%, 0.105 at 25\%; 0.083 (Vela), 0.069 at 50\%, 0.143 at 25\%; AURC 0.894/0.883. FinDVer internal pools are carved from official `testmini` and grouped by report (41/16/16 groups; 60/59/44 claims); testmini labels are used inside these pools for fitting, thresholding and frozen evaluation, while the official `test.json` split is read only by the locked-test evaluator. `Claim:`/`Evidence:` state serialization is documented; CodeXGLUE positive rates are 0.50/0.40/0.45; ProcessBench uses `[k] step` lines and an `ALL STEPS CORRECT` sentinel. The exact Noul/Choice questions are quoted in Method, and the anonymous repository link is in Limitations. The locked test was subsequently executed; see the Locked test entry above.

**Reference audit fix (2026-11-03).** Corrected Xin et al. (2021): third author is Yaoliang Yu, and the title is "The Art of Abstention: Selective Prediction and Error Regularization for Natural Language Processing" (ACL-IJCNLP 2021, pp. 1040-1051, DOI 10.18653/v1/2021.acl-long.84). Updated the Laya Studio web title to "Proper scoring rules: rewarding a model for honest probabilities". Rechecked Deusser et al. (2026): arXiv v2 lists four authors including Rajkumar Ramamurthy, so the entry is unchanged.

**Pre-submission audit fixes (2026-11-03).** FinDVer provenance now states that the official `test.json` annotations were publicly released in July 2026 (1,700 labelled rows), and that the locked test samples 60 rows from 14 reports. The Results sentence that called dev the direction-selection pool was corrected: the direction is frozen on `search_train`, and the dev/confirm difference is pool variability. Table 2 headers now mark Raw/Cost as percentage points. The ProcessBench conclusion was softened to "no stable, repeatable gain" and the 25% Vela point is labelled a small-sample fluctuation. "Pre-specified" is now "prespecified". The Deusser et al. entry keeps four authors because the current arXiv v2 record lists Tobias Deusser, Rajkumar Ramamurthy, Lorenz Sparrenberg and Rafet Sifa.

**Architecture figure replaced (2026-11-03).** Figure 1 now uses the provided `paper/acl/figures/fig_pipeline.jpg` (vertical 3:4, pastel fills, dark outlines, approved layout: input -> frozen model -> NOUL call -> band gate -> CHOICE/NOUL branches -> output, with the offline cache -> fitness -> GA/ES/NSGA-II loop). The caption states that both calls use the same frozen model.

**Table placement fix (2026-11-03).** Moved Table 1 to the start of Results and shortened all four table captions. Table 1 now opens the Results section, and Tables 2-4 sit with the analyses they report rather than being deferred to the references. References remain the final content; `aclpubcheck` is clean.

**Best-paper prose pass (2026-11-02).** Rewrote the Abstract (227 words, no em dashes) and shortened the Introduction from 1002 to 585 words across five paragraphs; detailed numbers were left to Results. Removed all E1-E5 labels and replaced them with narrative experiment descriptions ("the first experiment", "the second experiment", "the search comparison", "two boundary checks"). Replaced prose slash notation such as "CodeXGLUE/Laya" with "Laya on CodeXGLUE", and changed table row labels to "CodeXGLUE (Laya)". `check_draft.py` reports 0 errors and 1 minor aphoristic-contrast warning for the Introduction, and 0 errors / 0 warnings for the Abstract.

**E2 revision after ACL review (2026-11-02, offline).** `scripts/analyze_signed_utility.py` re-trains E2 on the signed target `Delta = 1[Choice correct] - 1[Noul correct]` — a per-example accuracy delta, not an additive macro-F1 increment — with the same deployment-visible features, group-aware three-fold OOF on `search_train`, dev threshold selection by cost-adjusted utility, and frozen confirm evaluation. The selected models have OOF Spearman -0.02, +0.19, +0.13 and -0.17 (every group-bootstrap CI includes zero); repair AUROC 0.36/0.74/0.46/0.40 and regression AUROC 0.61/0.33/0.71/0.36; confirm raw nets 0.0/0.0/0.0/-2.3 and cost-adjusted nets 0.0/0.0/-0.1/-2.8 points (FinDVer/Vela cost CI [-7.5,-0.1]); no cell is positive, and CodeXGLUE/Vela never switches (0/60). Always-switch is +1.7, 0.0, +13.6 and -2.3, so the predictor forgoes the FinDVer/Laya gain. `scripts/analyze_fixed_macro_f1.py` reports fixed-action macro-F1 deltas for all four cells and both splits; every group-bootstrap CI includes zero. Table 1 now reports true split sizes and Choice->Noul directions, Table 2 reports raw and cost-adjusted signed utility, ES seed 17 is labelled exploratory, and "pre-registered" is replaced by "pre-specified".

**Commands run.**
```powershell
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode -jobname=main_camera "\def\CAMERAREADY{}\input{main.tex}"
bibtex main_camera
pdflatex -interaction=nonstopmode -jobname=main_camera "\def\CAMERAREADY{}\input{main.tex}"  # twice
.venv\Scripts\python.exe scripts\run_aclpubcheck.py paper/acl/main_camera.pdf --paper_type long --output_dir paper/acl
cd paper\acl_zh; xelatex main.tex; bibtex main; xelatex main.tex; xelatex main.tex
```

**Not run / blocked.** The locked test is now run once under a frozen protocol. Remaining not-run items: Noul template wording audit beyond the quoted templates, real end-to-end latency for every searched policy, Jev external evaluation, and larger sample pools; these require new model calls or API budget and are reported as not run rather than filled with proxy numbers. The only positive confirm net-repair cell is FinDVer/Laya; it is reported as a lead for replication, not as a deployable gain.

## v4 gate table (2026-11-01; v3 frozen, no rewrite of old numbers)

| Gate | Verdict | Evidence |
|---|---|---|
| A0 audit | PASS | group manifests with train-only members, zero-overlap tests, parser fixes; full suite 207 passed at `f2cd089` (only authoritative count; older counts below are era-labeled history) |
| Stage 0 E2 evidence audit | PASS | 18/18 offline checks; path corrections; see `docs/AUDIT_V4_1.md` |
| A1 native | DONE | intent full-label baselines; code/math/findver unified 6/6 matrix (see paper §9): math 0.10 both, Vela findver collapse 0.458, Laya code switch−noul +0.20 sig |
| Stage 3 unified native | DONE 6/6 | code Laya 0.45/0.65 Vela 0.633/0.667; findver Laya 0.712/0.644 Vela 0.458/0.458; math 0.10/0.10; `results/v4/native/unified_*.summary.json` |
| A2 schema | DONE | legacy/Choice parser bug fixed; OOD note on wide_max1024 |
| A3 OFAT | FAILED | h96 zero flips, max384 harmful-only; no ES on budgets |
| E2 menu headroom | CONFIRMED | recall@10 0.94–0.98; menu beats full in 3/4 paired CIs; `results/v2/native/paired_menu_full.json` |
| E2 menu pilot (real calls) | FLAT IN NOISE | exhaustive-24 + random-12 both models, n=30: Vela 0.633–0.80, Laya 0.667–0.80; cross-process flips (Vela 7/12 ±1 row, Laya 6/12 up to ±3 rows) vs 0 within-process flips; cross-model corr 0.092; norm no-op (effective 12); `results/v2/menu/e2_joint_analysis.json` | GP stays blocked: lit floor is EvoPrompt 50/eval x~500 prompt-evals + full-test confirm, PromptBreeder ~100k+ example-evals; pass requires >=200/200/200 fresh rows (survey ses_e6962c962ffeYivpinJdzKndLb)
| Phase 4 code EA (GA vs Random, matched 24) | NO ADVANTAGE DEMONSTRATED | Laya GA 0.65 = fixed switch, +0.011 over Random (n.s.); Vela GA 0.689 vs Random 0.683 (n.s.), +0.022 over fixed (in seed noise); `results/v4/evolution/evo_code_*.json` |
| Phase 4 findver EA (matched 24) | NO ADVANTAGE | Laya GA 0.7175 vs Random 0.7119 (n.s.); Vela GA 0.463 < Random 0.475 | 
| Phase 5 transfer (offline) | ALL LOSE | every off-diagonal gap <= 0.0, worst -0.20; results/v4/evolution/transfer_matrix.json | v4.1 rerun (train-selected, macro-F1, search_train in-sample): max off-diagonal 0.0 (two ties), worst -0.1111, no positive transfer; findver/vela best genomes dict-identical to code/laya (noul-only plateau convergence); `results/v4_1/evolution/transfer_matrix.json`
| Phase 5 budget 12 vs 24 | NO SYSTEMATIC EDGE | GA flat, GA−Random sign flips by task |
| Phase 5 pop/mut sensitivity (code/Laya) | STABILITY NOT CEILING | pop8→0.65-0.66 at any mut; pop4 unstable 0.583; `sens_code_laya_*.json` |
| Phase 5 cross/elit/lam sweeps | NO PATTERN | 16 configs, GA 0.644-0.717, diffs in noise; `grid_*`, `lam_*` |
| Phase 5 GA-vs-Random significance | 12/12 ns | paired group-bootstrap CIs all include zero; `ga_vs_random_significance.json` (IN-SAMPLE; superseded by train/dev split below) |
| P0-2 isolation (train->dev->confirm) | SELECTION BIAS EXPOSED | v4 in-sample best 0.65 (search_dev) does not transfer; v4.1 train-selected 0.55 acc -> 0.45 dev (SIG negative vs switch) -> 0.55 confirm; eval keys renamed to report-neutral ga_report_* |
| Phase 4 2nd family ES (matched 24) | NO EDGE | v4 dev-search: Laya +0.017, Vela +0.017, both n.s.; v4.1 train-search rerun (fixed code): 6/6 ns, scalar diff +0.0013/+0.0074; agrees with GA |
| Phase 5 executed ablation | MECHANISM FOUND | gain over noul-only = switch rep itself (code SIG); band adds nothing over always-switch (11/12 ns, 1 seed SIG) |
| NSGA-II multi-objective (matched 24) | NO EDGE | v4 dev-search HV diff code -0.010/-0.007, math -0.0178/+0.021 (noise); v4.1 train-search rerun (fixed code): code +0.0007/-0.0406, math +0.0036/-0.048 |
| Math EA pilot (abstention) | EXPOSED, NULL | t=0.3 → 0.286 sel-acc at 11.7% cov; no useful operating point |
| NSGA-II deploy (dev-selected, confirm-held-out) | NONE FAVOR DEPLOY | dev 5/12 SIG negative, confirm 1/12 SIG negative (math/Vela s41 -0.0833), rest ns; frozen train pareto -> dev select -> confirm report; `nsga2_deploy_devconfirm.json` SUPERSEDES in-sample `nsga2_deploy_significance.json` (11/12 ns + 1 SIG neg on train) | v4.1 `results/v4_1/evolution/nsga2_deploy_significance.json`: only SIG cell is math/Vela s41 (-0.0833, favors random) |
| Traditional controllers | GRID TIES GA; LR COLLAPSES | threshold-best = GA everywhere except 1/12 seeds; LR router = noul-only on code; abstention hurts raw acc |
| v4.1 protocol (macro-F1, train-search) | NO EDGE | GA vs Random 12/12 ns on train caches (accuracy CIs; macro-F1 recompute: GA-vs-random all ns, GA-vs-switch 3 SIG positive in-sample train only = selection bias, dev+confirm all ns); train-selected code/Laya 0.55 train -> 0.45 dev -> 0.55 confirm; findver/Vela confirm GA 31/44 (0.7045) vs fixed switch 30/44 (0.6818), paired gap +0.0227 ns; pool gold 28/44 vs 28/59 dev); results/v4_1/evolution/ |
| NEAT multistep (Gate 3a) | BLOCKED (lit-backed 2026-11-01) | local: best cell code/Vela net +6/60 (binomial p~0.09, ns), all other cells net -1..+1 [`results/v4_1/evolution/complementarity_screen.json`]; routers in lit need MPI 6-13% + in-domain n>=200 (FrugalGPT/AutoMix/RouteLLM survey ses_e6962c962ffeYivpinJdzKndLb); pass requires held-out repair-regression >=+5pp (CI excl 0) AND disag>=15% AND OOF AUC>=0.65; NSGA-II runner itself implemented, only multistep policy search blocked |
| E2 surrogate | REJECTED | three-way agreement 0.62/0.75/0.85/0.78 < 0.9 bar; E2 GP must use real calls, needs budget approval |
| Batching distinct-view | DIAGNOSTIC ONLY | 4/4 categorical match but continuous shifts large; single-sample, fixed order; `results/v2/vela_batching_distinct*.json` |
| Budget 24->48 probe (code/Vela, pre-reg) | STOP AT 48 | GA 0.384 vs RND 0.384, gap 0.0 to three decimals; per-seed scalar gaps cost-only, accuracy CIs degenerately [0,0] ns; GA realized uniques 22/17/23 under cap 48; b24 edge vanished, protocol budgets_unique stops 96/192 (cap underutilized, not proven sufficient); `evo_train_code_vela_b48.json` + `ga_b48_significance.json` (accuracy CI, cost-blind) |
| E5 diagnostic fault map (exhaustive confidence-stratified, MAP-Elites-inspired) | DONE | 15 eligible / 13 dev-confirmed / 10 confirm-confirmed cells; top math/vela/mid S=0.9286 n=14; `results/v4_1/evolution/faultmap.json` + `scripts/run_faultmap.py` + `tests/test_run_faultmap.py` |
| EXP-01 complementarity+oracle (H1) | HEADROOM, NO NET | code/Laya headroom 0.233 repair 14/harmful 15 (net -1); others 0.067-0.10 net ≤ 0; math 0.0; group CIs; `action_complementarity.json` + `scripts/analyze_action_complementarity.py` |
| EXP-02 predictability OOF->dev->confirm (H2) | WEAK SIGNED SIGNAL, NO TRANSFER | signed-Delta OOF |Spearman| <= 0.19 (all group CIs include zero); confirm cost-adjusted nets <= 0; earlier repair-target OOF AUROC reached 0.92 but also failed on confirm; `signed_utility.json` + `scripts/analyze_signed_utility.py` |
| EXP-03 search landscape (H3) | FLAT, UNDERUSED | plateau-gen-0 in 15/21 runs; b48 uniques 22/17/23 of 48; `search_landscape.json` + `scripts/analyze_search_landscape.py` |
| EXP-04 group fault CIs | STABLE FAILURE | math high-severity cells group-CI LBs ≥ 0.5 across discover/dev/confirm; `group_faultmap.json` + `scripts/analyze_group_faultmap.py` |
| EXP-05 held-out transfer | 6/32 SIG, ALL NEGATIVE | frozen train genomes -> target dev/confirm, no re-search; none favor transfer; `transfer_heldout.json` + `scripts/analyze_transfer_heldout.py` |
| Mechanism figures | DONE | `paper/figures/{headroom,predictability,faultmap}.png` via `scripts/plot_mechanism_evidence.py` (deterministic, Agg) |
| ONNX parity | not_run | Torch FP32 stable, peak RSS < 2.2 GB; unnecessary |

> Track separation (Stage 0): the gate table + header above are the CURRENT v4 track.
> Everything below from "Three-action offline evaluation" through "NEAT gate diagnostics"
> is FROZEN HISTORICAL record (v1–v3, 2026-10-26/27) — do not extend, do not rewrite numbers.
> Path/test-count conflicts are adjudicated in `docs/AUDIT_V4_1.md`.

## Local machine and verified steps (from the user's pasted PowerShell log)

- Machine: AMD Ryzen 5, 16 GB installed RAM, but project should use at most about 4 GB because the computer must remain available for work.
- Project directory in the log: `C:\Users\32085\Desktop\codex-eacl-main\codex-eacl-main`.
- Python 3.12.12 virtual environment: `.venv`.
- PyTorch 2.14.1+cpu; CUDA unavailable; 3 PyTorch CPU threads.
- Laya 0.4.16, local source commit `b9fe351ce81e2d974bca2bf219c1e4030c0a05ea`.
- neat-python 2.0.0, datasets 5.1.0 and pyarrow 26.0.0 installed.
- Model cache: `convaiinnovations/laya`, revision `7b928d828b7b0e022f929d9bd2e44165aa270148`; the reported cached file size was about 846 MB.
- Eight pinned dataset split files were downloaded and `results/dataset_manifest.json` reports status passed.
- The five-row-per-dataset CPU smoke test reported status passed, and the subprocess return code for BANKING77, CLINC150 and MASSIVE en-US was 0.
- `pytest tests/ -q` reports 3 passed after the local smoke-runner test was corrected.
- Detailed per-action accuracy/latency and peak RSS are not present in the pasted terminal excerpt; read the local JSON reports before quoting them.
- Local repository/Git state must be verified before execution. Recent source changes are already on GitHub `main`; the user's Windows clone must pull them before running.

The above local setup and smoke-test facts are based on the user's terminal log pasted into the conversation. Do not treat a five-example smoke test as a research result.

## Persistent instructions and plans

- [`AGENTS.md`](AGENTS.md): research guardrails and save/commit protocol.
- [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md): full research plan.
- [`docs/LOW_MEMORY_EXECUTION_PLAN.md`](docs/LOW_MEMORY_EXECUTION_PLAN.md): local-only plan for roughly 4 GB available RAM.
- [`configs/experiment.yaml`](configs/experiment.yaml): CPU settings and pinned dataset revisions.
- [`scripts/check_environment.py`](scripts/check_environment.py): environment report.
- [`scripts/download_datasets.py`](scripts/download_datasets.py): pinned dataset downloader and SHA-256 manifest.
- [`scripts/run_baseline_smoke.py`](scripts/run_baseline_smoke.py): small CPU smoke test.
- [`.gitignore`](.gitignore): ignores model data, raw dataset files, virtual environment, the separate upstream Laya checkout, and the local Claude Code permission config.
- [`.claude/settings.local.json`](.claude/settings.local.json): local (git-ignored) Claude Code permission config for this folder only — `bypassPermissions` mode plus an explicit allow list, per user request. This file is machine-local and is never committed or pushed.

## Dataset and model pins

- BANKING77: `mteb/banking77`, revision `18072d2685ea682290f7b8924d94c62acc19c0b2`.
- CLINC150: `clinc/clinc_oos`, revision `155b9c710419136e17307b80d0a13e68cd46b4ec`, plus split; in-scope and OOS should be evaluated separately.
- MASSIVE en-US: `SetFit/amazon_massive_intent_en-US`, revision `f7672a018e8ceb37fc0184dcfbb7e665155ffea6`.
- Laya model revision: `7b928d828b7b0e022f929d9bd2e44165aa270148`.

## Status matrix

| Step | Status | Evidence / next action |
|---|---|---|
| Full plan and project instructions in GitHub | committed | See the docs above |
| Local Python and dependencies | passed | Python 3.12.12; PyTorch CPU; Laya and NEAT-related dependencies installed |
| Model checkpoint download | passed | Model revision above is in local HF cache |
| Public dataset download | passed | Eight pinned files and SHA-256 manifest |
| Tiny CPU smoke test | passed | Three datasets return code 0 |
| Unit/structure tests | passed | 3 passed from `pytest tests/ -q` |
| Detailed baseline accuracy and latency | passed (pilot) | BANKING77 train 50, CLINC150 validation 30, MASSIVE validation 30 action caches; see pilot table |
| Fixed train/dev manifest | passed | `scripts/make_split_manifest.py`; `results/splits/banking77_train_dev_manifest.json` (77 classes, 385 train, 231 dev, disjoint) |
| Per-example action cache | passed | `scripts/build_action_cache.py`; SINGLE-first features, cascade costs, latency percentiles, pairwise overlaps |
| Oracle action gap | measured (pilot) | BANKING77 +0.12, CLINC150 +0.033, MASSIVE +0.067 over best fixed strategy |
| NEAT and controller baselines | simple baselines complete; NEAT implementation committed, not run | Use `scripts/run_neat_cv.py` on the fixed 3-shot cache; no hosted runner or test data |
| Three-action offline evaluation | done 2026-10-27 | `scripts/run_three_action.py`; 1-shot/3-shot Pareto in `results/pilot/banking77_three_action_*.json` |
| Temperature calibration | done 2026-10-27 | `scripts/calibrate_temperature.py`; T fit on train only; `results/pilot/banking77_calibration_3shot.json` |
| CV stability (3-fold OOF on 3-shot train) | done 2026-10-27 | `scripts/run_cv_stability.py`; choice beats numeric under both weight settings; `results/pilot/banking77_cv_stability.json` |
| Local Git/GitHub sync | passed | Commit `7a3458f0211ec1df2a311dec6517fe8d9e0fde59` pushed to `main` |
| GitHub-hosted experiments | disabled/not used | User requested all installation, data and model runs be performed on the user's computer. The CPU bootstrap GitHub Actions workflow has been removed to avoid executing experiments in GitHub's environment. |

## Three-action offline evaluation + calibration (2026-10-27)

All offline on fixed caches (train 1-shot n=77 / 3-shot n=231, dev n=231). Decisions use TRAIN-estimated mean costs only, never per-sample dev latency. 13/13 tests pass.

| Method (dev n=231) | 1-shot acc / ms | 3-shot acc / ms |
|---|---:|---:|
| Best fixed (tournament) | 0.5541 / 5766 | 0.5541 / 5766 |
| Best threshold cascade | 0.5584 / 5131 | 0.5541 / 4661 |
| Binary decision tree | 0.4329 / 2889 | 0.5325 / 4413 |
| Tri-action lam=0 | 0.4848 / 3993 | 0.5195 / 3798 |
| Tri-action lam=2e-05 | 0.4329 / 3058 | 0.4805 / 3214 |
| Tri-action + choice ablation lam=0 (3-shot only, C=0.2) | — | 0.5541 / 4026 |
| Tri-action + choice ablation lam=2e-05 | — | 0.5325 / 3406 |
| Oracle (post-hoc) | 0.7056 / 2871 | 0.7056 / 2871 |

Full Pareto tables: `results/pilot/banking77_three_action_1shot.json`, `results/pilot/banking77_three_action_3shot.json`.

Interpretation:
- Tri-action without category info beats binary LR but stays below best fixed; the binary action design was indeed part of the limitation, but features remain the binding constraint.
- The single controlled choice ablation (6 numeric + one-hot initial_choice, C=0.2, 3-shot only) matches best-fixed accuracy (0.5541) at ~30% lower mean cost (4026 vs 5766 ms). Hypothesis only: 77-category one-hot on 231 train samples carries overfit risk; needs seed/subset replication before any claim.
- Calibration (T=4.60 fit on 3-shot train): dev NLL 4.95→2.87, Brier 0.91→0.79, ECE 0.36→0.16. Routing with calibrated confidence: dev 0.5541 at 4921 ms vs raw 0.5541 at 4661 ms — reliability improves, routing does not. Keep calibration as analysis, not a core contribution.
- No 5-shot cache, no NEAT. Next: replicate choice-ablation stability across seeds/subsets before deciding on 5-shot.

## Offline error analysis (2026-10-27; replay only, no tuning)

`scripts/analyze_cached_errors.py` replays locked controllers (fit on 3-shot train only) on dev (n=231) and confirmation (n=77, post-hoc). 17/17 tests pass.

| Split | single | wide | tournament | thr-cascade | numeric | choice | all-wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev acc | 0.4069 | 0.5195 | 0.5541 | 0.5541 | 0.5541 | 0.5758 | 68 |
| dev avoidable | 69 | 43 | 35 | 35 | 35 | 30 | — |
| conf acc | 0.4805 | 0.5455 | 0.6494 | 0.5974 | 0.5714 | 0.6234 | 20 |
| conf avoidable | 20 | 15 | 7 | 11 | 13 | 9 | — |

Class pattern (dev, 77 classes): upgrade-to-tournament helps 34 classes, harms 16 (e.g. `transfer not received by recipient`, `wrong amount of cash received`, `pin blocked` — tournament never right yet chosen), 45 classes have at least one upgrade-fixable sample, 5 classes all-wrong under all strategies.
Latency extremes (≥60 s, raw kept): confirmation idx 26/27 tournament (~2858 s / ~2192 s) + idx 25 wide (~104 s); both tournament rows wrong under all strategies.

Interpretation: routing errors are class-concentrated, not uniform noise — but with 3 train samples/class the controllers cannot reliably learn which classes are upgrade-harm. On confirmation, fixed tournament still leads (0.6494) and even has fewer avoidable errors (7) than choice (9). No overall-edge claim; threshold cascade stays the main baseline. Next: no new inference; decide only whether error patterns justify any further work.

## Independent confirmation (2026-10-27, GO, locked config, evaluated once)

Frozen: code `cda918d`, confirmation manifest seed 23 (77 samples, 1/class, disjoint from all train/dev), Laya `b9fe351`, model rev `7b928d8`, 2 threads, single process. Eval provenance `working_tree_dirty=true` reflects only the run's own new output files; code unchanged since freeze. Eval script re-executed once after deleting its own untracked log sidecars (identical locked config/data — no tuning; disclosed here).

| Confirmation (n=77) | accuracy | mean cum. ms | p95 cum. ms | mix (s/w/t) |
|---|---:|---:|---:|---|
| numeric-only (unweighted, C=1.0) | 0.5714 | 70294 | 8897 | 21/17/39 |
| numeric+choice (unweighted, C=0.2) | 0.6234 | 42069 | 8762 | 14/22/41 |
| fixed single / wide / tournament | 0.4805 / 0.5455 / 0.6494 | 2125 / 6007 / 71641 | — | — |

Paired choice−numeric: +0.0519 (+4/77), bootstrap 95% CI [−0.026, 0.130] (plain paired, 5000 reps; 1/class precludes stratification). McNemar discordants: choice-only 7 vs numeric-only 3; both-correct 41, both-wrong 26.

Cost caveat: two confirmation rows (idx 26/27, tournament) hit transient extremes (~2858 s / ~2192 s, same pattern as the earlier MASSIVE outliers; both rows wrong under all strategies so accuracy is unaffected). Mean costs are contaminated; medians are normal (single 2033, wide 4442, tournament 5821 ms). Raw values kept, not deleted.

Interpretation: direction replicates the CV finding (choice ≥ numeric) but the 77-sample CI covers zero — not a stable-gain claim. Fixed tournament (0.6494) still leads on accuracy at far higher cost. Decision: no 5-shot, no NEAT, no reuse of this set for tuning. Keep threshold cascade as main baseline; next step is error analysis, not more inference.

## CV stability on 3-shot train cache (2026-10-27, offline)

3-fold OOF within `banking77_train3shot_cache.jsonl` (231 samples; fold k holds out the k-th sample of each class → 77 OOF / 154 fit; ≈2-shot scale). Unweighted LR is the primary probability estimator, balanced LR the control. Costs from fold-train only; fixed lambda grid; 16/16 tests pass.

| OOF (n=231) | unweighted acc / ms | balanced acc / ms |
|---|---:|---:|
| numeric lam=0 | 0.5844 / 5502 | 0.5455 / 3718 |
| choice lam=0 | 0.6061 / 5493 | 0.5801 / 3954 |
| numeric lam=2e-05 | 0.5758 / 4690 | 0.4978 / 3110 |
| choice lam=2e-05 | 0.6061 / 4738 | 0.5195 / 3199 |
| fixed tournament (train ref) | 0.6017 | 0.6017 |

Paired choice-vs-numeric OOF diff with stratified bootstrap 95% CI:
- unweighted lam=0: +0.0216 [0.0000, 0.0433]; lam=2e-05: +0.0303 [0.0087, 0.0519]
- balanced lam=0: +0.0346 [0.0087, 0.0606]; lam=2e-05: +0.0216 [0.0000, 0.0433]

Interpretation:
- The choice advantage replicates under BOTH probability settings (not an artifact of class_weight), at lam=0 and lam=2e-05 with lower or equal cost. Per the audit decision table this points to an independent confirmation experiment, not to 5-shot or NEAT.
- At higher lambdas both models collapse to near-single and the gap vanishes, as expected.
- Next (gated): hold out a 77-sample confirmation set from manifest train samples unused so far, run new Laya inference once with the locked config, evaluate once. No 5-shot, no test touch, no NEAT until then.

## Controller baselines on BANKING77 (2026-10-26)

Train cache: 77 class-balanced 1-shot examples from official `train`. Dev cache: 231 held-out examples from the same fixed manifest. All methods use only initial SINGLE features and cumulative cascade costs.

| Method | Dev accuracy | Mean cumulative ms | Mean cumulative calls |
|---|---:|---:|---:|
| Best fixed (tournament) | 0.5541 / 0.5541 | 5766.4 | 3.000 |
| Confidence threshold | 0.5584 / 0.5541 | 5131.2 / 4660.6 | 2.810 / 2.593 |
| Margin threshold | 0.5584 / 0.5541 | 5131.2 / 4660.2 | 2.810 / 2.593 |
| Entropy-confidence threshold | 0.5584 / 0.5541 | 5131.2 / 4660.6 | 2.810 / 2.593 |
| Logistic regression (binary, scaled) | 0.4329 / 0.4848 | 2827.1 / 3508.0 | 1.082 / 1.394 |
| Decision tree (depth 3, binary) | 0.4329 / 0.5325 | 2889.4 / 4412.6 | 1.100 / 2.065 |
| Small MLP (8 units, binary, scaled) | 0.4069 / 0.4069 | 2174.6 / 2043.8 | 1.035 / 1.000 |
| Random routing | 0.5152 | 4102.3 | 2.030 |
| Oracle (post-hoc) | 0.7056 | 2870.9 | 1.416 |

Columns for learned/threshold rows are 1-shot / 3-shot dev accuracy and cost. Labels are binary upgrade targets tied to the concrete TRAIN-chosen upgrade (tournament in both runs). Features are the locked 6-feature set with scaler fitted on train only for LR/MLP.

Interpretation:
- Threshold cascades match or slightly beat best fixed at lower cost, but the 1-shot gain is 1/231 samples and not a stable accuracy claim.
- After the label fix, decision tree improves from 0.4329 (1-shot) to 0.5325 (3-shot), closer to threshold behavior; LR also improves with more data.
- Dev failure modes (n=231): 27 tournament-only fixes, 12 wide-only fixes, 30 fixed by both, 31 single-correct-but-upgrade-wrong, 68 all-wrong, 63 all-correct.
- Upgrade-gain cases have lower median confidence (0.73) than upgrade-loss cases (0.99), so confidence carries signal but overlaps heavily.
- No 5-shot cache and no NEAT yet; decided after this correction.

## Low-memory pilot results (2026-10-26)

All pilots used the frozen Laya 0.4.16 checkpoint, CPU threads=2, and `train`/`validation` splits only. Raw per-example caches are local JSONL; summaries are small JSON files under `results/pilot/`.

| Dataset | Split | N | Best fixed | Best fixed acc. | Oracle acc. | Oracle gain | Peak RSS (MB) | Notes |
|---|---|---:|---|---:|---:|---:|---:|---|
| BANKING77 | train | 50 | WIDE | 0.6400 | 0.7600 | +0.1200 | 2144.9 | single 0.46, wide 0.64, tournament 0.54; mean latency single 2037ms, wide 2399ms, tournament 3871ms |
| CLINC150 | validation | 30 | TOURNAMENT | 0.8333 | 0.8667 | +0.0333 | 2166.1 | single 0.60, wide 0.7333, tournament 0.8333; modest oracle headroom |
| MASSIVE en-US | validation | 30 | WIDE | 0.6667 | 0.7333 | +0.0667 | 2116.4 | two cached examples had extreme latency (single 1.87e6 ms, tournament 8.8e5 ms); targeted retests of indices 8 and 9 were normal (single 1.68-1.77s, tournament 2.57-2.87s), so the extremes are treated as transient, not deleted |

Interpretation:
- There is measurable oracle headroom on BANKING77 (+0.12) and smaller headroom on CLINC150 (+0.033) and MASSIVE (+0.067).
- Peak RSS stayed below 2.2 GB, so the 3.5 GB ceiling was not approached.
- WIDE is a strong fixed baseline; TOURNAMENT is expensive (about 2 Laya calls per example) and not uniformly better.
- Before NEAT, implement controller baselines and lock a protocol. Test leakage must be avoided: use only train/validation labels for controller training and thresholds.

## Targeted anomaly replay + NEAT pipeline (2026-10-27; source committed, local runs pending)

The user attributes the three extreme confirmation latencies to Windows sleep. Existing raw records are retained. New code:
- `scripts/rerun_anomaly_rows.py`: validates frozen manifest/cache text and label, reruns only cache positions 25 (WIDE), 26 (TOURNAMENT), 27 (TOURNAMENT), requests Windows sleep prevention, writes separate files and never overwrites original costs.
- `scripts/build_action_cache.py`: now requests temporary Windows system-sleep prevention during long inference and records whether it was active.
- `scripts/run_neat_cv.py`: cache-only 3-fold OOF evaluation on the existing 3-shot train cache; numeric-only and numeric+initial_choice inputs; preset lambdas and seeds; fold-only scalers/encoders/costs; compares with LR, threshold cascade and fixed strategy. No Laya calls.
- `scripts/train_neat_controller.py`: after the OOF result selects a configuration, fits a final controller on train cache only and writes a local ignored pickle artifact.
- `scripts/make_neat_confirmation_manifest.py`: reserves a fresh one-example-per-class manifest excluding the complete train pool, dev, and the prior inspected confirmation set.
- `scripts/evaluate_neat_confirmation.py`: evaluates a locked artifact once on the new confirmation cache without fitting or tuning on its labels.

These scripts are committed, but none of the new Laya replay, NEAT evolution, fresh cache build, or one-shot evaluation has been executed on the user's Windows machine. Do not report any NEAT gain until the saved local results demonstrate it.

### Anomaly rerun result (local, 2026-10-27)

`results/pilot/banking77_anomaly_rerun.summary.json` (status passed, `windows_sleep_prevention_active: true`, 2 threads, CPU, peak RSS 2134 MB): tournament old mean 2,523,885 ms → rerun 2,927.5 ms (n=2); wide old 103,809.9 ms → rerun 1,752.7 ms (n=1). `accuracy_changed_on_rerun: 0`, `choices_changed_on_rerun: 0`, text/gold verified, originals not overwritten. The extremes are confirmed transient (sleep-pollution hypothesis now has rerun support); original values retained as history.

### Full NEAT OOF grid result (local, 2026-10-27) — gate FAILED

`results/pilot/banking77_neat_cv.json` (status passed; real neat-python evolution, pop 30 × 20 gens × 3 folds × 3 seeds × 3 lambdas × 2 feature modes + matched fixed-topology EA). OOF accuracy / mean cum. ms:

| Policy (OOF) | acc | ms |
|---|---:|---:|
| choice_lr lam=2e-05 (matched) | 0.6061 | 4738 |
| threshold_trainfit | 0.5887 | 4736 |
| neat_choice lam=2e-05 seed 17 (primary) | 0.5844 | 4929 |
| neat_choice lam=2e-05 seed 23 / 41 | 0.5931 / 0.5887 | 4675 / 4659 |
| fixed_ea_choice lam=2e-05 seeds 17/23/41 | 0.5758 / 0.5844 / 0.5887 | 4663 / 4269 / 4275 |
| oracle posthoc | 0.7100 | 2815 |

Paired bootstrap (primary vs baselines): vs choice_lr −0.0216 [−0.056, +0.013]; vs threshold −0.0043 [−0.030, +0.022]; vs fixed −0.0173 [−0.048, +0.009]. Best NEAT genomes stayed tiny (3 nodes, 4–5 connections).

Verdict per pre-registered gate: NEAT does not beat threshold cascade or matched LR on OOF; fixed-topology EA also below choice_lr. Fresh NEAT confirmation NOT launched. Next: inspect fitness/action/feature diagnostics before deciding whether a larger cached training set is justified; no blind generation increase, no test touch.

## NEAT gate diagnostics (2026-10-27, offline; 5-shot follow-up NOT launched)

`scripts/analyze_neat_diagnostics.py` + `results/analysis/banking77_neat_diagnostics.json` (30/30 tests pass). The 63-record progress log stays local-only (git-ignored JSONL); the compact diagnostics JSON is committed.

Fold stability (choice, λ=2e-05): train fitness 0.51–0.58; OOF acc 0.55–0.64; action mix swings wildly across folds for the same config (e.g. seed 17 fold 2 {8,1,68} vs seed 41 fold 1 {0,35,42}). Genomes stay tiny (3–5 nodes, 24–32 connections for choice mode).
Held-out correctness AUC (folds): single 0.71–0.83, wide 0.62–0.82, tournament 0.57–0.70 — weak, fold-unstable signals. Accuracy-first routing already fixes 73–94% of upgrade-fixable held-out samples (numeric) without any cost term; +choice does not consistently improve the fix rate (fold 1: 0.58 vs 0.79).
Conclusion: no evidence that more generations would help — the binding constraint is weak/fold-unstable features on 154-sample folds, not search budget. The separately-registered 5-shot OOF question (does more data lift controllers?) remains open but is NOT launched by this result.

## Next actions (test split remains locked)

1. DONE: anomaly rerun (transient confirmed, predictions unchanged, originals kept).
2. DONE: NEAT smoke + full OOF grid — gate FAILED, fresh confirmation not launched.
3. Next: inspect fitness/action/feature diagnostics; decide only then whether a larger cached training set is justified as a separately registered follow-up.
4. No test split, no reuse of the older confirmation set for tuning.

## Commands for the local Windows machine

From the repository root after syncing the latest `main`:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -q

.\.venv\Scripts\python.exe scripts\rerun_anomaly_rows.py

.\.venv\Scripts\python.exe scripts\run_neat_cv.py `
  --out results/pilot/banking77_neat_cv_smoke.json `
  --progress results/pilot/banking77_neat_cv_smoke.progress.jsonl `
  --pop-size 10 --generations 2 --seeds 17 --lambdas 2e-5

# Only if the smoke run passes:
.\.venv\Scripts\python.exe scripts\run_neat_cv.py `
  --out results/pilot/banking77_neat_cv.json `
  --progress results/pilot/banking77_neat_cv.progress.jsonl `
  --pop-size 30 --generations 20 --seeds 17,23,41 --lambdas 0,2e-5,5e-5
```

For a later one-shot NEAT confirmation (only after locking the configuration): train the controller, create `banking77_neat_confirmation_manifest.json`, use `scripts/build_action_cache.py --dataset banking77 --manifest results/splits/banking77_neat_confirmation_manifest.json --manifest-subset confirmation --strategies single,wide,tournament --threads 2 --out results/pilot/banking77_neat_confirmation_cache.jsonl`, then run `scripts/evaluate_neat_confirmation.py` once. Do not start this confirmation stage until the OOF report is reviewed.

## Resource limits and research integrity

- Run one inference process at a time; set `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, and `TOKENIZERS_PARALLELISM=false`.
- Keep peak memory under roughly 3.5 GB and stop if Windows becomes sluggish.
- Do not commit model weights, raw datasets, the virtual environment or large caches.
- Do not tune anything using final-test results.
- No new accuracy gains are claimed until measured, saved and checked.
