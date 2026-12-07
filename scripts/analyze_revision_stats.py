#!/usr/bin/env python3
"""A6: paired group-bootstrap tests for the revision baselines.

Compares A1/A2/A3 policies on macro-F1 and the protocol objective J, per cell,
pool, and GA seed.  All inputs are committed caches/JSONs; no model calls.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evolution import CascadeGenome, decide  # noqa: E402
from evolution.revision import (  # noqa: E402
    CELL_SPECS,
    assert_labels,
    choice_correct,
    load_rows,
    noul_correct,
)

LAM = 0.05
PRIMARY = "macro_f1"


def git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception:
        return None


def policy_genome(genome: CascadeGenome):
    def policy(row):
        return decide(genome, row.get("noul_p"), bool(row.get("switch_correct", False)), row["gold"])
    return policy


def policy_fixed(action: str, task: str):
    if action == "noul":
        return lambda row: (noul_correct(row), 1)
    if action == "choice":
        return lambda row: (choice_correct(row, task), 1)
    raise ValueError(action)


def pair_rows(rows: list, policy) -> list[tuple]:
    out = []
    for row in rows:
        ok, calls = policy(row)
        out.append((row["group_id"], int(bool(ok)), row["key"], bool(row["gold"]), int(calls)))
    return out


def macro_f1(pairs: list[tuple]) -> float:
    tp = sum(1 for _, c, _, g, _ in pairs if c and g)
    tn = sum(1 for _, c, _, g, _ in pairs if c and not g)
    fp = sum(1 for _, c, _, g, _ in pairs if not c and not g)
    fn = sum(1 for _, c, _, g, _ in pairs if not c and g)
    f1pos = 2 * tp / max(2 * tp + fp + fn, 1)
    f1neg = 2 * tn / max(2 * tn + fn + fp, 1)
    return (f1pos + f1neg) / 2


def j_score(pairs: list[tuple]) -> float:
    calls = sum(c for _, _, _, _, c in pairs) / max(len(pairs), 1)
    return macro_f1(pairs) - LAM * (calls - 1.0)


def _metric(pairs: list[tuple], which: str) -> float:
    return macro_f1(pairs) if which == "macro_f1" else j_score(pairs)


def _p_value(boots: np.ndarray) -> float:
    if len(boots) == 0:
        return 1.0
    b = min(int((boots <= 0).sum()), int((boots >= 0).sum()))
    # Bootstrap p-values are floored at 2/(B+1); p=0 is not attainable.
    return float(min(1.0, 2.0 * (b + 1) / (len(boots) + 1)))


def _summary(pairs: list[tuple]) -> dict:
    calls = sum(p[4] for p in pairs) / max(len(pairs), 1)
    return {
        "macro_f1": round(macro_f1(pairs), 4),
        "j": round(j_score(pairs), 4),
        "calls_per_row": round(float(calls), 4),
        "n": len(pairs),
        "n_groups": len({p[0] for p in pairs}),
    }


def paired_test(a_pairs: list[tuple], b_pairs: list[tuple], n_boot: int = 5000, seed: int = 17) -> dict:
    if len(a_pairs) != len(b_pairs):
        raise ValueError("length mismatch")
    if [p[2] for p in a_pairs] != [p[2] for p in b_pairs]:
        raise ValueError("row-id order mismatch")
    if [p[3] for p in a_pairs] != [p[3] for p in b_pairs]:
        raise ValueError("gold mismatch")
    if [p[0] for p in a_pairs] != [p[0] for p in b_pairs]:
        raise ValueError("group order mismatch")
    groups = sorted({p[0] for p in a_pairs})
    by_group_a = {g: [p for p in a_pairs if p[0] == g] for g in groups}
    by_group_b = {g: [p for p in b_pairs if p[0] == g] for g in groups}
    identical_correctness = all(pa[1] == pb[1] for pa, pb in zip(a_pairs, b_pairs))
    identical_calls = all(pa[4] == pb[4] for pa, pb in zip(a_pairs, b_pairs))
    cost_only = identical_correctness and not identical_calls
    rng = np.random.RandomState(seed)
    boots = {"macro_f1": [], "j": []}
    n_single_class = 0
    for _ in range(n_boot):
        sample = rng.choice(groups, size=len(groups), replace=True)
        pa = [p for g in sample for p in by_group_a[g]]
        pb = [p for g in sample for p in by_group_b[g]]
        if len({p[3] for p in pa}) < 2:
            n_single_class += 1
        for which in ("macro_f1", "j"):
            boots[which].append(_metric(pb, which) - _metric(pa, which))
    out = {
        "identical_predictions": identical_correctness,
        "identical_correctness": identical_correctness,
        "identical_calls": identical_calls,
        "cost_only": cost_only,
        "n": len(a_pairs),
        "n_groups": len(groups),
        "n_single_class_resamples": n_single_class,
        "a": _summary(a_pairs),
        "b": _summary(b_pairs),
        "delta_calls_per_row": round(
            sum(p[4] for p in b_pairs) / max(len(b_pairs), 1)
            - sum(p[4] for p in a_pairs) / max(len(a_pairs), 1),
            4,
        ),
    }
    for which in ("macro_f1", "j"):
        arr = np.asarray(boots[which], dtype=float)
        est = _metric(b_pairs, which) - _metric(a_pairs, which)
        lo, hi = np.percentile(arr, [2.5, 97.5]) if len(arr) else (0.0, 0.0)
        degenerate = bool(arr.size == 0 or float(np.ptp(arr)) < 1e-12)
        inferential = not degenerate and not (which == "j" and cost_only)
        out[which] = {
            "est": round(float(est), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "excludes_zero": bool(lo > 0 or hi < 0),
            "p_value": round(_p_value(arr), 6),
            "degenerate": degenerate,
            "inferential": inferential,
        }
    out["seed"] = seed
    out["n_boot"] = n_boot
    return out


def _a5_net(rows: list, mask: list[bool], task: str) -> tuple[float, int, int]:
    n = len(rows)
    total = 0
    switched = 0
    for row, use in zip(rows, mask):
        if not use:
            continue
        switched += 1
        total += int(choice_correct(row, task)) - int(noul_correct(row))
    return (total / max(n, 1) - LAM * switched / max(n, 1), switched, total)


def paired_utility_test(rows: list, mask_a: list[bool], mask_b: list[bool],
                        task: str, n_boot: int = 5000, seed: int = 17) -> dict:
    """Paired group bootstrap for A5 net utility (both - prob)."""
    if len(rows) != len(mask_a) or len(rows) != len(mask_b):
        raise ValueError("rows and masks must have the same length")
    by_group = {}
    for i, row in enumerate(rows):
        by_group.setdefault(row["group_id"], []).append(i)
    groups = sorted(by_group)
    rng = np.random.RandomState(seed)
    est_a, sw_a, sum_a = _a5_net(rows, mask_a, task)
    est_b, sw_b, sum_b = _a5_net(rows, mask_b, task)
    same_net_delta = sum_a == sum_b
    cost_only = (mask_a == mask_b) or (same_net_delta and mask_a != mask_b)
    boots = []
    for _ in range(n_boot):
        sample = rng.choice(groups, size=len(groups), replace=True)
        idx = [i for g in sample for i in by_group[g]]
        sub_rows = [rows[i] for i in idx]
        sa = _a5_net(sub_rows, [mask_a[i] for i in idx], task)[0]
        sb = _a5_net(sub_rows, [mask_b[i] for i in idx], task)[0]
        boots.append(sb - sa)
    arr = np.asarray(boots, dtype=float)
    lo, hi = np.percentile(arr, [2.5, 97.5]) if len(arr) else (0.0, 0.0)
    degenerate = bool(arr.size == 0 or float(np.ptp(arr)) < 1e-12)
    return {
        "est_pp": round(100.0 * float(est_b - est_a), 2),
        "ci95_pp": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "excludes_zero": bool(lo > 0 or hi < 0),
        "p_value": round(_p_value(arr), 6),
        "degenerate": degenerate,
        "inferential": not degenerate and not cost_only,
        "same_net_delta": same_net_delta,
        "cost_only": cost_only,
        "n_boot": n_boot,
        "seed": seed,
        "n_groups": len(groups),
        "switches_a": sw_a,
        "switches_b": sw_b,
        "sum_delta_a": sum_a,
        "sum_delta_b": sum_b,
    }


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [1.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        prev = max(prev, val)
        adjusted[idx] = prev
    return adjusted


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _genome(d: dict) -> CascadeGenome:
    return CascadeGenome(lo=float(d["lo"]), hi=float(d["hi"]), use_second=int(d["use_second"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--boots", type=int, default=5000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.boots <= 0:
        raise SystemExit("--boots must be positive")

    final = ROOT / "results" / "v4_1" / "final"
    a1_raw = _load(final / "choice_only_baseline.json")
    a2_raw = _load(final / "grid_22.json")
    a3_raw = _load(final / "exhaustive_band.json")
    for name, payload in (("A1", a1_raw), ("A2", a2_raw), ("A3", a3_raw)):
        if payload.get("status") != "passed":
            raise SystemExit(f"{name} input status is not passed: {payload.get('status')}")
    a1, a2, a3 = a1_raw["data"], a2_raw["data"], a3_raw["data"]
    for name, data in (("A2", a2), ("A3", a3)):
        for cell, payload in data.items():
            if payload.get("selected_on") != "search_train":
                raise SystemExit(f"{name}/{cell}: selected_on is not search_train")
    comparisons = []

    def add(family, label, cell, split, a_pairs, b_pairs, kind="selection",
            baseline_action=None, selected_genome=None, duplicate_of=None,
            ga_seed=None):
        result = paired_test(a_pairs, b_pairs, n_boot=args.boots)
        result.update({
            "family": family,
            "label": label,
            "cell": cell,
            "split": split,
            "kind": kind,
            "baseline_action": baseline_action,
            "selected_genome": selected_genome,
            "duplicate_of": duplicate_of,
            "same_baseline": duplicate_of is not None,
            "ga_seed": ga_seed,
        })
        if kind == "oracle_descriptive":
            result["oracle_descriptive"] = True
            result["inferential"] = False
            for which in ("macro_f1", "j"):
                result[which]["inferential"] = False
        comparisons.append(result)

    expected_seeds = {"17", "23", "41", "59", "73"}
    for cell, task in ((c, CELL_SPECS[c]["task"]) for c in CELL_SPECS):
        baseline = a1[cell]
        train_action = baseline["train_selected_best_fixed_action"]
        for split in ("dev", "confirm"):
            rows = load_rows(cell, split)
            check = assert_labels(rows, task)
            if check["unknown"] or check["missing_switch_correct"]:
                raise SystemExit(f"{cell}/{split}: unusable labels: {check}")
            noul = pair_rows(rows, policy_fixed("noul", task))
            choice = pair_rows(rows, policy_fixed("choice", task))
            train_fixed = pair_rows(rows, policy_fixed(train_action, task))
            desc_action = baseline["splits"][split]["descriptive_best_fixed_action"]
            desc_fixed = pair_rows(rows, policy_fixed(desc_action, task))
            add("a1_fixed", "choice_minus_noul", cell, split, noul, choice,
                kind="fixed_action")
            ga_path = final / f"ga5_{cell}.json"
            ga = _load(ga_path)
            if set(ga.get("per_seed", {})) != expected_seeds:
                raise SystemExit(f"{cell}: unexpected GA seeds {sorted(ga.get('per_seed', {}))}")
            for seed, seed_data in ga["per_seed"].items():
                g = _genome(seed_data["ga"]["best"])
                ga_pairs = pair_rows(rows, policy_genome(g))
                add("a1_ga", f"ga_s{seed}_minus_train_fixed", cell, split,
                    train_fixed, ga_pairs, kind="selection",
                    baseline_action=train_action, ga_seed=seed)
                add("a1_ga_heldout", f"ga_s{seed}_minus_heldout_oracle_fixed",
                    cell, split, desc_fixed, ga_pairs, kind="oracle_descriptive",
                    baseline_action=desc_action, ga_seed=seed,
                    duplicate_of=(f"ga_s{seed}_minus_train_fixed"
                                  if desc_action == train_action else None))
            for name, payload in (("a2", a2[cell]), ("a3", a3[cell])):
                g = _genome(payload["selected_train"]["genome"])
                selected = pair_rows(rows, policy_genome(g))
                add(f"{name}_selected", f"{name}_minus_train_fixed", cell, split,
                    train_fixed, selected, kind="selection",
                    baseline_action=train_action,
                    selected_genome=payload["selected_train"]["genome"])
                same_baseline = desc_action == train_action
                add(f"{name}_descriptive", f"{name}_minus_heldout_oracle_fixed",
                    cell, split, desc_fixed, selected, kind="oracle_descriptive",
                    baseline_action=desc_action,
                    selected_genome=payload["selected_train"]["genome"],
                    duplicate_of=f"{name}_selected" if same_baseline else None)

    a5_path = final / "utility_text_features.json"
    if a5_path.exists():
        a5_raw_for_tests = _load(a5_path)
        if a5_raw_for_tests.get("status") != "passed":
            raise SystemExit(f"A5 input status is not passed: {a5_raw_for_tests.get('status')}")
        for cell, task in ((c, CELL_SPECS[c]["task"]) for c in CELL_SPECS):
            rows = load_rows(cell, "confirm")
            for kind in ("logreg3", "tree3", "ridge"):
                cell_data = a5_raw_for_tests["data"][cell]
                mask_prob = cell_data["arms"]["prob"]["models"][kind]["confirm_mask"]
                mask_both = cell_data["arms"]["both"]["models"][kind]["confirm_mask"]
                result = paired_utility_test(
                    rows, mask_prob, mask_both, task, n_boot=args.boots, seed=17
                )
                result.update({
                    "family": "a5_incremental",
                    "label": f"a5_both_minus_prob_{kind}",
                    "cell": cell,
                    "split": "confirm",
                    "kind": "a5_incremental",
                    "baseline_action": "prob",
                    "selected_genome": None,
                    "duplicate_of": None,
                    "same_baseline": False,
                })
                comparisons.append(result)

    # Holm within each family, separately for macro-F1 and J.
    # Degenerate/zero-variance comparisons are kept descriptive and are not
    # treated as sampling evidence (p is forced to 1 for the Holm step).
    for family in sorted({c["family"] for c in comparisons}):
        all_idx = [i for i, c in enumerate(comparisons) if c["family"] == family]
        excluded = {
            i for i in all_idx
            if comparisons[i].get("same_baseline", False)
            or comparisons[i].get("oracle_descriptive", False)
        }
        idx = [i for i in all_idx if i not in excluded]
        for i in excluded:
            comparisons[i]["independent_evidence"] = False
            if family == "a5_incremental":
                comparisons[i]["p_holm"] = 1.0
                comparisons[i]["reject_holm"] = False
            else:
                for which in ("macro_f1", "j"):
                    comparisons[i][which]["p_holm"] = 1.0
                    comparisons[i][which]["reject_holm"] = False
        if family == "a5_incremental":
            pvals = [
                1.0 if (comparisons[i]["degenerate"] or comparisons[i].get("cost_only", False))
                else comparisons[i]["p_value"]
                for i in idx
            ]
            adj = holm(pvals) if pvals else []
            for i, p in zip(idx, adj):
                comparisons[i]["p_holm"] = round(float(p), 6)
                comparisons[i]["reject_holm"] = bool(
                    p < 0.05
                    and not comparisons[i]["degenerate"]
                    and not comparisons[i].get("cost_only", False)
                )
            continue
        for which in ("macro_f1", "j"):
            pvals = [
                1.0 if (
                    comparisons[i][which]["degenerate"]
                    or (which == "j" and comparisons[i].get("cost_only", False))
                )
                else comparisons[i][which]["p_value"]
                for i in idx
            ]
            adj = holm(pvals) if pvals else []
            for i, p in zip(idx, adj):
                c = comparisons[i]
                c[which]["p_holm"] = round(float(p), 6)
                c[which]["reject_holm"] = bool(
                    p < 0.05
                    and not c[which]["degenerate"]
                    and not (which == "j" and c.get("cost_only", False))
                )

    a5_path = final / "utility_text_features.json"
    if a5_path.exists():
        a5_raw = _load(a5_path)
        a5_tests = {}
        for c in comparisons:
            if c["family"] != "a5_incremental":
                continue
            kind = c["label"].replace("a5_both_minus_prob_", "")
            a5_tests.setdefault(c["cell"], {})[kind] = {
                "est_pp": c["est_pp"],
                "ci95_pp": c["ci95_pp"],
                "cost_only": c["cost_only"],
                "same_net_delta": c["same_net_delta"],
                "degenerate": c["degenerate"],
                "inferential": c["inferential"],
                "p_value": c["p_value"],
                "p_holm": c.get("p_holm", 1.0),
                "reject_holm": c.get("reject_holm", False),
            }
        a5 = {
            "status": a5_raw.get("status"),
            "scope_complete": a5_raw.get("scope_complete"),
            "confirm_inspected": a5_raw.get("confirm_inspected"),
            "multiplicity": a5_raw.get("multiplicity"),
            "inferential": True,
            "family": "a5_incremental",
            "note": "12 within-model both_minus_prob comparisons; Holm in comparisons; degenerate [0,0] and same_net_delta/cost_only comparisons are forced p=1 and not treated as evidence.",
            "incremental_guard_note": "Use incremental_tests.*.inferential/reject_holm; excludes_zero alone is unsafe for cost-only rows.",
            "incremental_tests": a5_tests,
            "incremental": {
                cell: a5_raw.get("data", {}).get(cell, {}).get("incremental_signal")
                for cell in CELL_SPECS
            },
        }
    else:
        a5 = {"status": "not_run", "note": "A5 output missing"}

    if args.smoke:
        out = ROOT / "results" / "v4_1" / "revision" / "smoke" / "revision_stats.json"
    else:
        out = Path(args.out) if args.out else final / "revision_stats.json"
        if not out.is_absolute():
            out = ROOT / out
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repo_commit": git_sha(),
        "protocol": "v4.1-revision-v2",
        "experiment": "A6 paired group-bootstrap stats",
        "analysis_type": "inferential",
        "metric": PRIMARY,
        "lam": LAM,
        "model_calls": 0,
        "n_boot": args.boots,
        "smoke": bool(args.smoke),
        "seeds": [17, 23, 41, 59, 73],
        "cells": list(CELL_SPECS),
        "inputs": [
            "results/v4_1/final/choice_only_baseline.json",
            "results/v4_1/final/grid_22.json",
            "results/v4_1/final/exhaustive_band.json",
            "results/v4_1/final/ga5_<cell>.json",
            "results/v4_1/final/utility_text_features.json",
        ],
        "n_comparisons": len(comparisons),
        "status": "smoke_passed" if args.smoke else "passed",
        "a5_status": a5.get("status"),
        "families": {
            family: {
                "m": len([
                    c for c in comparisons
                    if c["family"] == family
                    and not c.get("same_baseline", False)
                    and not c.get("oracle_descriptive", False)
                ]),
                "n_duplicates": len([
                    c for c in comparisons
                    if c["family"] == family and c.get("same_baseline", False)
                ]),
                "n_oracle_descriptive": len([
                    c for c in comparisons
                    if c["family"] == family and c.get("oracle_descriptive", False)
                ]),
                "labels": [
                    c["label"] for c in comparisons
                    if c["family"] == family
                    and not c.get("same_baseline", False)
                    and not c.get("oracle_descriptive", False)
                ],
            }
            for family in sorted({c["family"] for c in comparisons})
        },
        "comparisons": comparisons,
        "a5_incremental": a5,
        "notes": [
            "Paired group bootstrap resamples groups, not rows; both policies use the same resample.",
            "Holm is applied within each family, separately for macro-F1 and J.",
            "identical_predictions/identical_correctness=true means the two policies are row-identical; zero-width intervals are not evidence of equivalence.",
            "cost_only=true means identical predictions but different calls/row; the difference is arithmetic cost, not sampling evidence.",
            "degenerate=true comparisons are kept descriptive and excluded from Holm rejection.",
            "a1_ga_heldout and a2/a3_descriptive are heldout-oracle diagnostics (fixed action chosen on the same heldout pool); they are excluded from Holm and are not confirmatory tests.",
            "a1_ga comparisons use the train-selected fixed action, not a heldout-selected baseline.",
            "`seed` is the bootstrap RNG seed; use `ga_seed` for the GA seed on a1_ga/a1_ga_heldout rows.",
            "code_vela's band class cannot represent 1-call CHOICE-only; its A2/A3 J deficit is the extra call, not a search failure.",
            "FinDVer cells have 16 resampling groups (44 confirm rows); 5 GA seeds are 8 cell/split blocks, not 40 independent experiments.",
            "A5 is a 12-comparison within-model family; Holm is applied. Degenerate [0,0] masks and same_net_delta/cost_only comparisons are forced p=1 (not sampling evidence).",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
