# A5-B protocol addendum — feature incremental value for signed Δ

> Status: frozen before implementation. Baseline commit: `0267778`.
> Scope: reviewer point 7 (“utility predictors use only one scalar probability”).
> This addendum only adds offline feature analyses; no new NOUL/CHOICE calls.

## 1. Target

For each row, with `y_i = 1[CHOICE correct] - 1[NOUL correct] ∈ {-1,0,+1}`,
predict the **signed incremental value of the second action**, not whether the
first action is correct. Features must be available **before** deciding to run
CHOICE. CHOICE output, its probability, and its correctness are labels only.

## 2. Data and splits

- Cells: all four for text-only arms; hidden-state arms now cover **both** models
  (`laya` and `vela`). Laya has no documented hidden-state API; the addendum
  below records that its loaded `Agent.model` is used as an exploratory,
  input-only encoder. `code_vela`, `findver_vela`, `code_laya`, `findver_laya`.
- `search_train` for OOF fitting, `search_dev` for threshold selection,
  `confirm` for one frozen report.
- `confirm` was already inspected in A5. Results here are **post-hoc /
  exploratory**, not a new independent confirmation. The paper must say so.
- Group-disjoint checks are mandatory (`assert_disjoint_groups`).

## 3. Feature families

| ID | Family | Definition | Deployment-safe? |
|---|---|---|---|
| B0 | probability baseline | `p`, `|p-0.5|`, entropy + a fixed spline on `p` (nonlinear p-only baseline) | yes |
| B1 | structure / lexical | code: length, lines, branch/loop/call counts, nesting depth, operator and identifier counts, comment ratio; FinDVer: claim/evidence lengths, word overlap, number/negation counts, length ratio | yes |
| B2 | lexical semantic | word 1–2 gram TF-IDF → TruncatedSVD 16, fitted on train only (LSA; no neural sentence encoder is installed) | yes |
| B3 | hidden states | frozen input forward for the exact cached NOUL request, first token and state-span mean from the last layer + fixed layer 15 (Vela 15/22; Laya `hidden_states[15]` of 28 layers), PCA 16 fitted on train only | yes |
| B5 | rescue/harm dual head | deferred to `not_run` before the full run; the three-class signed target remains the primary control | — |

No task/model one-hot, class prior, project ID, gold, `switch_correct`,
`switch_choice`, or CHOICE output. Hidden states come from an input-only forward
of the same frozen revision, not from the NOUL answer.

## 4. Evaluation

- Grouped 3-fold OOF on train for scoring models.
- Threshold selected on dev by cost-adjusted utility `J`; confirm evaluated once.
- Metrics: OOF Spearman, repair AUROC, regression/harm AUROC, confirm raw and
  cost-adjusted net utility, macro-F1, switches/rows, extraction cost.
- Paired group bootstrap (5,000) for confirm differences vs B0; report intervals.
  Because confirm was already inspected, this is exploratory and no confirmatory
  Holm claim is made unless a valid paired p-value is added and frozen first.
- Report effective n (FinDVer 16 groups) and the post-hoc status.

## 5. Acceptance / stop rules

- B3 is the decisive arm for reviewer point 7. If Vela hidden extraction cannot
  run on CPU within 30 min and <3.5 GB, record `blocked` and do not claim it.
- Laya hidden states are attempted only if its package exposes a documented
  hidden-state API; otherwise `not_available` is recorded and the paper keeps the
  scope limit.
- If a feature arm improves dev but not confirm, report it as non-transfer, not
  as a positive result.
- If no arm improves, the claim is: “in this sample/feature budget, no reliable
  increment beyond the probability baseline was detected”, not “features are
  useless”.

## 6. Addendum 2026-12-09: Laya hidden-state arm

The original protocol limited B3 to Vela and allowed Laya only via a documented
hidden-state API. Laya's public adapter has none. To answer reviewer point 7 for
both models, the Laya arm now uses the loaded `Agent.model` encoder directly:
state `{"message": text}`, single NOUL question, the same `_encode_state` and
`collate_items` path as the cached call. This is private-API, exploratory, and
input-only; it does not read the NOUL/CHOICE answer. Laya truncates to
`max_len=512` exactly as the cache does, so truncation is faithful, not a
mismatch. Mean pooling excludes the closing separator. If the private interface
changes or fails, the arm is recorded as `blocked`, not silently skipped.

## 8. Addendum 2026-12-09: exact inference, truncation sensitivity, B5

Pre-declared before the sensitivity/B5 run.

1. **Exact group sign-flip replaces percentile-only inference.** For every
   non-degenerate arm-minus-B0 comparison, the confirm statistic is the raw
   signed-utility difference. The resampling unit is the group; with <=20 groups
   enumerate all sign flips, otherwise use 100,000 Monte Carlo flips with the
   add-one correction. Report the one-sided p for "arm better than B0". If
   p >= 0.05, the arm is descriptive even if its bootstrap interval excludes 0.
2. **B3 truncation sensitivity.** For `code_laya` only, drop truncated rows from
   train/dev/confirm, refit B0 and B3 (PCA on the filtered train), reselect the
   threshold on the filtered dev, and evaluate once on the filtered confirm.
   Report n rows/groups. `findver_laya` truncated-only is descriptive; its
   group-excluded confirm subset has 3 rows / 2 groups and is `not_identifiable`.
3. **B5 dual-head.** Targets `1[Delta=+1]` and `1[Delta=-1]`, two separate
   `StandardScaler + LogisticRegression(C=1)` heads, score difference
   `P(+1)-P(-1)`. Features: B0 only and B0+B2 (the only positive arm's family);
   no B3, no C/class-weight search. A head with fewer than 5 train positives is
   `not_identifiable` and not fitted. Compare to B0 on the same OOF/dev/confirm
   rule. Acceptance for an increment: confirm cost CI excludes 0, exact
   group-flip p < 0.05, OOF Spearman CI excludes 0, and dev >= B0.
4. **Point 7 label.** After sensitivity+B5: SOLVED only if coverage, target
   re-parameterization, exact inference and claim discipline all hold; otherwise
   ADDRESSED/PARTIAL. B5 is the required target parameterization.

## 9. Cost accounting

Record one-time extraction wall time, peak RSS, number of forwards, and whether
extraction can share the NOUL forward. Cache features under
`results/v4_1/features/`; do not commit model weights.
