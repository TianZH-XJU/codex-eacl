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

- Cells: `code_vela`, `findver_vela` for hidden-state arms (Vela only), all four
  cells for text-only arms.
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
| B3 | Vela hidden states | frozen Vela input forward for the exact cached NOUL request (`{"message": text}`, one NOUL question), BOS and state-span mean from last layer + fixed layer 15/22, PCA 16 fitted on train only | yes |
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

## 6. Cost accounting

Record one-time extraction wall time, peak RSS, number of forwards, and whether
extraction can share the NOUL forward. Cache features under
`results/v4_1/features/`; do not commit model weights.
