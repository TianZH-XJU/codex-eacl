# MENTOR_FEEDBACK_RESPONSE.md — EACL 2027 SRW revision change log

> Paper: *When Evolutionary Routing Fails: Action Complementarity and Utility Prediction in Structured Decision Models*
> Feedback: EACL 2027 SRW pre-submission mentorship, 2026-12-04 (Bruno Emanuel Martins)
> Repository snapshots: submission baseline `9076e5d` (2026-11-03); frozen experiment protocol `9c010898`; current revision PDF snapshot after the final rebuild (see `git rev-parse HEAD`).
> This is a revision change log, not a formal ARR/OpenReview rebuttal. It records what changed and where.

## Summary

We thank the mentor for a detailed and constructive report. The revision keeps the empirical finding, but tightens its scope and answers the four main concerns:

1. **Presentation**: the abstract and terminology were rewritten in plain language; the `14/60` sentence was corrected.
2. **Novelty**: Related Work now states explicitly that prior work already established that confidence-based deferral can fail; the contribution is the structured-decision-model measurement and decomposition, not the phenomenon itself.
3. **Reproducibility**: GA/ES/NSGA-II settings, seeds, and stopping rules are now in a table and text.
4. **Baselines and features**: a one-call CHOICE-only baseline, deterministic 22-point grid, exact 1,831-candidate band enumeration, and a lightweight text-feature arm were added; the old two-call fixed-switch comparison is no longer the primary baseline.

## Point-by-point changes

| Mentor point | Change | Location / evidence |
|---|---|---|
| Abstract uses too much jargon and does not motivate the problem | Abstract rewritten in plain language (~220 words): problem → current-probability vs action-value distinction → method → findings → implication. Removed `gross repair`, `confirm cells`, `signed incremental utility`, `band policy class`, `locked test`. | `paper/acl/main.tex:49-68`; Chinese mirror `paper/acl_zh/main.tex:35-49` |
| `14 of the 60 NOUL errors` is factually wrong; use relative rates | Corrected to 14/27 NOUL errors (51.9%), 15/33 correct NOUL answers (45.5%), 14/60 rows (23.3%), 15/60 (25.0%), net −1 row (−1.7pp). English and Chinese updated. | `paper/acl/sec_intro.tex:38-42`; `paper/acl/sec_results.tex:8-14`; `paper/acl_zh/sec_intro.tex:48-52`; `paper/acl_zh/sec_results.tex:4-10` |
| Oracle/headroom need intuitive definitions | Table 1 caption defines headroom as oracle gain over the better fixed action; Results explains it is an upper bound, not a deployable gain. | `paper/acl/tables/tab_complementarity.tex:4-8`; `paper/acl/sec_results.tex:6-13` |
| GA/ES/NSGA-II implementation details are missing | Added a settings table and prose: population, initialisation, selection, crossover/mutation, stopping; seeds ≠ population; GA requests 3 generations but runs 2 effective at budget 24; NSGA-II uses accuracy + negative cost, not macro-F1 + cost. | `paper/acl/sec_method.tex:82-99`; `paper/acl/tables/tab_algorithms.tex` |
| Budget 24 is arbitrary; larger budgets can be considered | Deterministic search now bounds the policy class: 22-point grid (budget-matched) and exact 1,831-candidate band enumeration. A4 (96-budget GA) was not run because exact enumeration already finds the in-class train optimum and it does not transfer; the limitation is signal/transfer, not budget. | `paper/acl/sec_results.tex:96-125`; `results/v4_1/final/grid_22.json`; `results/v4_1/final/exhaustive_band.json`; `REVISION_PROTOCOL.md §11` |
| A low-dimensional space should use simple deterministic search | Added `grid_22` (21 `l<h` bands + never-switch = 22) and exact breakpoint enumeration (1,830 intervals + never = 1,831), same `J = macro-F1 − 0.05(calls/row−1)`, selected on `search_train`, evaluated on dev/confirm. | `src/evolution/revision.py`; `scripts/build_revision_baselines.py`; `results/v4_1/final/grid_22.json`, `exhaustive_band.json` |
| Fixed CHOICE always pays for NOUL; add a one-call CHOICE-only baseline | Added CHOICE-only at 1 call/row; Method states the CHOICE question does not consume the NOUL answer, so 1-call CHOICE is valid. The fixed switch still costs 2 calls. Results compare NOUL-only, CHOICE-only, fixed switch, GA, grid, exact band. | `paper/acl/sec_method.tex:45-49`; `paper/acl/sec_results.tex:96-101`; `results/v4_1/final/choice_only_baseline.json`; `paper/acl/tables/tab_revision_search.tex` |
| Utility predictors use only one scalar probability | Added (i) a nine-feature text arm and (ii) an exploratory A5-B sweep: structural counts, 16-d train-fitted LSA, frozen input hidden states (PCA-16) for **both** models, exact group sign-flip, Laya truncation refit, and a dual-head signed target (B5). Result: no reproducible increment; 24 comparisons, 17 degenerate/switch-only, 7 non-degenerate (two switch-all). The only accuracy-bearing increment (+6.48, FinDVer/Laya B2 LSA) is descriptive: exact $p=0.125$ (floor with 3 contributing groups); its confirm policy net (6.25) is below the two-call +8.64 baseline and its dev net (1.36) trails the probability-only baseline (1.53). Laya's CodeXGLUE untruncated refit still spans zero ($+6.88$ $[-8.28,+22.34]$, $p=0.34$); FinDVer/Laya hidden states never switch. B5 adds no reliable increment in 0/3 identifiable cells. Point 7 is ADDRESSED/PARTIAL, not SOLVED. | `paper/acl/sec_results.tex`; `scripts/analyze_feature_incremental.py`; `scripts/analyze_a5b_sensitivity.py`; `scripts/extract_laya_hidden.py`; `scripts/extract_vela_hidden.py`; `results/v4_1/final/feature_incremental.json`; `results/v4_1/final/a5b_sensitivity.json` |
| Novelty vs classifier cascades / learning to defer | Related Work now says prior work already established that confidence-based deferral can fail; contribution is the structured-decision-model measurement of net complementarity, signed action-value predictability, recalibration invariance, and exact threshold-class enumeration. | `paper/acl/sec_related.tex:44-68`; Chinese mirror `paper/acl_zh/sec_related.tex:44-52` |
| “No GA genome beats the better fixed action” is too strong | Replaced with scoped claims: 0/40 GA macro-F1 intervals exclude zero; point estimates split 7 positive / 7 negative / 26 ties; one negative J rejection (CodeXGLUE/Vela dev seed 41, −0.0751 [−0.1521,−0.0358], ~half from extra calls). The old locked-test clause is removed and the old locked test is not reused because its cost basis was the two-call policy. | `paper/acl/main.tex:66-68`; `paper/acl/sec_results.tex:102-130`; `results/v4_1/final/revision_stats.json` |
| References are in a smaller font | Removed the explicit `\footnotesize`; references now follow the ACL template default (10pt against an 11pt body). Rebuilt camera PDF and ran aclpubcheck. | `paper/acl/main.tex`; `paper/acl/main_camera.pdf`; `paper/acl/aclpubcheck_run.log` (`All Clear!`) |
| Confirm set was not fresh | Disclosed that confirm pools were inspected during analysis and are report-only; no confirm-based model selection. | `paper/acl/sec_design.tex:100-102`; `paper/acl/sec_results.tex:130-131`; `paper/acl/sec_conclusion.tex:23-28` |

## What was not run, and why

- **A4 (96-budget GA):** not run. Exact enumeration finds the in-class train optimum; the failure is transfer/signal, not search budget. A larger GA budget cannot change the representational limit that a two-call band cannot express one-call CHOICE.
- **A7 (locked-test CHOICE-only):** not run. The old locked test used the two-call cost basis; reusing it would not be a clean comparison under the one-call baseline.
- **A8 (real latency / Jev):** not run. Requires external API/latency measurement; the paper's cost term is call count and is reported as such.

## Verification

- `pytest tests/ -q`: **235 passed**
- English PDF: 10 pages total, content exactly 8 pages (references start on p.9), no overfull boxes.
- Chinese PDF: 15 pages, no overfull boxes, no undefined citations.
- `scripts/run_aclpubcheck.py paper/acl/main_camera.pdf --paper_type long`:

```text
Checking paper/acl/main_camera.pdf
All Clear!
aclpubcheck: no errors or warnings.
```

## Remaining work before submission

- Point 7 stays **ADDRESSED / PARTIAL** in the response; do not relabel it SOLVED.
- D2 OpenReview Direct Submission (requires the user's OpenReview account and final anonymity check).
