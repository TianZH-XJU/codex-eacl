#!/usr/bin/env python3
"""A5: lightweight text features for signed CHOICE-minus-NOUL utility.

The original E2 predictor used only probabilities derived from the first NOUL
call.  This script keeps that probability arm as a control, adds a text arm
built only from deployable input-text lengths, and adds a combined prob+text
arm for the actual incremental-signal test.  It deliberately excludes
task/model one-hot features (constant within a cell), class priors (constant
within a cell), project IDs (possible group leakage) and ProcessBench (no
NOUL->CHOICE signed utility target).

Zero new model calls: text is reconstructed from the task adapters and joined
to the committed caches by key, group and gold.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_signed_utility as S  # noqa: E402
from evolution.revision import (  # noqa: E402
    CELL_SPECS,
    assert_labels,
    cache_path,
    load_rows,
    noul_correct,
    choice_correct,
)
from tasks.code import CodeAdapter  # noqa: E402
from tasks.findver import FindverAdapter  # noqa: E402

ADAPTERS = {"code": CodeAdapter(), "findver": FindverAdapter()}
TEXT_SPLIT = {"train": "search_train", "dev": "search_dev", "confirm": "confirm"}
KINDS = ("logreg3", "tree3", "ridge")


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


def load_text_rows(task: str, split: str) -> list:
    adapter = ADAPTERS[task]
    # Large limit: the adapter shuffles groups, and code train has >10k rows;
    # the join below still requires exact cache-key coverage.
    return adapter.load_rows(TEXT_SPLIT[split], 1_000_000, 17)


def join_text(cache_rows: list, text_rows: list) -> list[str]:
    cache_keys = [row["key"] for row in cache_rows]
    if len(set(cache_keys)) != len(cache_keys):
        raise ValueError("duplicate cache row key")
    by_key = {}
    for row in text_rows:
        key = row["key"]
        if key in by_key:
            raise ValueError(f"duplicate text row key {key!r}")
        by_key[key] = row
    missing = []
    texts = []
    for row in cache_rows:
        text_row = by_key.get(row["key"])
        if text_row is None:
            missing.append(row["key"])
            continue
        if bool(text_row["gold"]) != bool(row["gold"]):
            raise ValueError(f"gold mismatch for {row['key']!r}")
        if text_row.get("group_id") != row.get("group_id"):
            raise ValueError(f"group mismatch for {row['key']!r}")
        texts.append(text_row["text"])
    if missing:
        raise ValueError(f"missing {len(missing)} text rows, e.g. {missing[:5]}")
    return texts


def code_features(text: str) -> list[float]:
    lines = text.splitlines()
    nonempty = [line for line in lines if line.strip()]
    return [
        float(len(text)),
        float(len(text.split())),
        float(len(lines)),
        float(len(nonempty)),
        float(max((len(line) for line in nonempty), default=0)),
    ]


def findver_features(text: str) -> list[float]:
    body = text.split("Evidence:", 1)
    claim = body[0].replace("Claim:", "", 1).strip()
    evidence = body[1].strip() if len(body) == 2 else ""
    return [
        float(len(claim)),
        float(len(evidence)),
        float(len(evidence.split())),
        float(len(claim.split())),
        float(len(claim)) / float(len(evidence) + 1),
    ]


FEATURE_NAMES = {
    "code": ["chars", "words", "lines", "nonempty_lines", "max_line_chars"],
    "findver": ["claim_chars", "evidence_chars", "evidence_words", "claim_words", "claim_evidence_ratio"],
}


def build_x(rows: list, texts: list[str], task: str) -> np.ndarray:
    if len(rows) != len(texts):
        raise ValueError("rows and texts must have the same length")
    fn = code_features if task == "code" else findver_features
    return np.asarray([fn(text) for text in texts], dtype=float)


def delta(rows: list, task: str) -> np.ndarray:
    return np.asarray(
        [int(choice_correct(r, task)) - int(noul_correct(r)) for r in rows],
        dtype=int,
    )


def assert_disjoint_groups(rows_by_split: dict) -> None:
    sets = {split: {r["group_id"] for r in rows} for split, rows in rows_by_split.items()}
    for a, b in (("train", "dev"), ("train", "confirm"), ("dev", "confirm")):
        overlap = sets[a] & sets[b]
        if overlap:
            raise ValueError(f"{a}/{b} group overlap: {sorted(overlap)[:5]}")


def confirm_baselines(rows: list, task: str) -> dict:
    d = delta(rows, task)
    n = len(d)
    never = 0.0
    always = float(d.mean()) - 0.05 if n else 0.0
    return {
        "n": n,
        "never_switch_cost_pp": 0.0,
        "always_switch_cost_pp": round(100.0 * always, 2),
        "sum_delta": int(d.sum()),
    }


def expected_from_proba(model, X):
    proba = model.predict_proba(X)
    out = np.zeros(len(X), dtype=float)
    for j, cls in enumerate(model.classes_):
        out += float(cls) * proba[:, j]
    return out


def fit_full(X, y, kind):
    if len(set(np.asarray(y).tolist())) < 2:
        const = float(np.mean(np.asarray(y, dtype=float)))
        return lambda Z: np.full(len(Z), const, dtype=float)
    if kind == "logreg3":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        model.fit(X, y)
        return lambda Z: expected_from_proba(model, Z)
    if kind == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(X, y)
        return lambda Z: model.predict(Z)
    if kind == "tree3":
        model = DecisionTreeClassifier(max_depth=3, random_state=17)
        model.fit(X, y)
        return lambda Z: expected_from_proba(model, Z)
    raise ValueError(kind)


def threshold_for_json(value):
    if value is None or not math.isfinite(float(value)):
        return None, True
    return round(float(value), 6), False


def arm_report(rows_by_split, X_by_split, task: str, boots: int) -> dict:
    train, dev, confirm = rows_by_split["train"], rows_by_split["dev"], rows_by_split["confirm"]
    Xtr, Xdev, Xconf = X_by_split["train"], X_by_split["dev"], X_by_split["confirm"]
    ytr = delta(train, task)
    groups = np.asarray([r["group_id"] for r in train])
    # Make per-arm bootstrap CIs reproducible; paired comparisons use their own seed.
    S.RNG = np.random.RandomState(17)
    models = {}
    for kind in KINDS:
        scores = S.oof_scores(Xtr, ytr, groups, kind)
        rho = float(spearmanr(scores, ytr).statistic) if len(set(ytr.tolist())) > 1 else None
        oof_spearman = round(rho, 4) if rho is not None and np.isfinite(rho) else None
        if oof_spearman is None:
            oof_ci = None
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                oof_ci = S.bootstrap_spearman(ytr, scores, groups, n_boot=min(boots, 2000))
        repair_auroc = S.safe_auroc((ytr == 1).astype(int), scores)
        # Match analyze_signed_utility.py: a good downward score ranks y=-1 low,
        # so the AUROC is computed on the negated score.
        regression_auroc = S.safe_auroc((ytr == -1).astype(int), -scores)
        score_fn = fit_full(Xtr, ytr, kind)
        dev_scores = score_fn(Xdev)
        threshold, dev_net = S.select_threshold(dev, dev_scores)
        conf_scores = score_fn(Xconf)
        mask = conf_scores >= threshold
        conf_net = S.net_utility(confirm, mask)
        conf_net.update(S.bootstrap_net_cis(confirm, mask, n_boot=boots))
        t_json, never = threshold_for_json(threshold)
        models[kind] = {
            "oof_spearman": oof_spearman,
            "oof_spearman_ci95": oof_ci,
            "oof_spearman_n_boot": min(boots, 2000) if oof_spearman is not None else None,
            "repair_auroc": repair_auroc,
            "regression_auroc": regression_auroc,
            "dev_t": t_json,
            "dev_t_is_never_switch": never,
            "dev_net": dev_net,
            "confirm_net": conf_net,
            "confirm_mask": [bool(x) for x in mask.tolist()],
        }
    champion = max(models, key=lambda k: models[k]["dev_net"]["cost"])
    return {
        "models": models,
        "champion": champion,
        "descriptive_dev_champion": champion,
        "champion_note": "dev-cost argmax; cross-arm champion comparisons are invalid because champions/thresholds differ",
        "champion_report": models[champion],
    }


def paired_net_bootstrap(rows, mask_a, mask_b, n_boot: int = 5000, seed: int = 17) -> dict:
    """Paired group bootstrap for cost(net_b) - cost(net_a) on the same rows."""
    if len(rows) != len(mask_a) or len(rows) != len(mask_b):
        raise ValueError("rows and masks must have the same length")
    by_group = {}
    for i, row in enumerate(rows):
        by_group.setdefault(row["group_id"], []).append(i)
    groups = sorted(by_group)
    if not groups:
        return {"est_pp": 0.0, "ci95_pp": [0.0, 0.0], "excludes_zero": False}
    rng = np.random.RandomState(seed)
    est = S.net_utility(rows, mask_b)["cost"] - S.net_utility(rows, mask_a)["cost"]
    # raw signed-utility difference and repair/regression counts
    delta = np.asarray(
        [int(bool(r["switch_correct"])) - int(noul_correct(r)) for r in rows], dtype=int
    )
    raw_est = float(np.mean(delta * np.asarray(mask_b, int)) - np.mean(delta * np.asarray(mask_a, int)))
    rep_b = int(np.sum((delta == 1) & np.asarray(mask_b, bool)))
    rep_a = int(np.sum((delta == 1) & np.asarray(mask_a, bool)))
    reg_b = int(np.sum((delta == -1) & np.asarray(mask_b, bool)))
    reg_a = int(np.sum((delta == -1) & np.asarray(mask_a, bool)))
    boots = []
    for _ in range(n_boot):
        sample = rng.choice(groups, size=len(groups), replace=True)
        idx = [i for g in sample for i in by_group[g]]
        sub_rows = [rows[i] for i in idx]
        a = [mask_a[i] for i in idx]
        b = [mask_b[i] for i in idx]
        boots.append(S.net_utility(sub_rows, b)["cost"] - S.net_utility(sub_rows, a)["cost"])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "est_pp": round(100.0 * float(est), 2),
        "ci95_pp": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "excludes_zero": bool(lo > 0 or hi < 0),
        "raw_est_pp": round(100.0 * raw_est, 2),
        "repair_diff": rep_b - rep_a,
        "regression_diff": reg_b - reg_a,
        "switches_a": int(np.sum(mask_a)),
        "switches_b": int(np.sum(mask_b)),
        "effectively_degenerate": bool(
            np.sum(mask_a) == 0 or np.sum(mask_b) == 0 or abs(raw_est) < 1e-12
        ),
        "n_boot": n_boot,
        "seed": seed,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="all")
    ap.add_argument("--boots", type=int, default=5000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.boots <= 0:
        raise SystemExit("--boots must be positive")

    cells = list(CELL_SPECS) if args.cells == "all" else [c.strip() for c in args.cells.split(",") if c.strip()]
    if not cells:
        raise SystemExit("no cells selected")
    unknown = [c for c in cells if c not in CELL_SPECS]
    if unknown:
        raise SystemExit(f"unknown cells: {unknown}")

    out = Path(args.out) if args.out else (
        ROOT / "results" / "v4_1" / "revision" / "smoke" / "utility_text_features.json"
        if args.smoke
        else ROOT / "results" / "v4_1" / "final" / "utility_text_features.json"
    )
    if not out.is_absolute():
        out = ROOT / out

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repo_commit": git_sha(),
        "protocol": "v4.1-revision-v2",
        "experiment": "A5 lightweight text features for signed utility",
        "analysis_script": "scripts/analyze_utility_text_features.py",
        "analysis_type": "pre-specified_secondary",
        "inferential_scope": "secondary; A6 applies Holm to the 12 within-model comparisons",
        "confirm_inspected": True,
        "model_calls": 0,
        "smoke": bool(args.smoke),
        "cells": cells,
        "lam": S.LAM,
        "boots": args.boots,
        "text_loader": {"split_map": TEXT_SPLIT, "seed": 17, "limit": 1_000_000},
        "multiplicity": "uncorrected per-cell/per-model intervals; A6 applies Holm if used as a family",
        "status": "partial",
        "feature_notes": {
            "probability_arm": "p, |p-0.5|, entropy (control)",
            "text_arm": "input-text length features only; no task/model one-hot, no class prior, no project ID",
            "both_arm": "probability + text (tests incremental signal beyond p)",
            "ratio_note": "claim_evidence_ratio = len(claim)/(len(evidence)+1), smoothed",
            "excluded": ["ProcessBench (no NOUL->CHOICE signed utility)", "hidden states (would need new forward calls)"],
        },
        "data": {},
    }

    for cell in cells:
        spec = CELL_SPECS[cell]
        task = spec["task"]
        rows_by_split = {split: load_rows(cell, split) for split in ("train", "dev", "confirm")}
        assert_disjoint_groups(rows_by_split)
        checks = {split: assert_labels(rows, task) for split, rows in rows_by_split.items()}
        for split, check in checks.items():
            if check["unknown"] or check["missing_switch_correct"]:
                raise ValueError(f"{cell}/{split}: target label unusable: {check}")
        texts_by_split = {
            split: join_text(rows, load_text_rows(task, split))
            for split, rows in rows_by_split.items()
        }
        X_prob = {split: S.features(rows) for split, rows in rows_by_split.items()}
        X_text = {
            split: build_x(rows, texts_by_split[split], task)
            for split, rows in rows_by_split.items()
        }
        X_both = {
            split: np.hstack([X_prob[split], X_text[split]])
            for split in ("train", "dev", "confirm")
        }
        prob = arm_report(rows_by_split, X_prob, task, args.boots)
        text = arm_report(rows_by_split, X_text, task, args.boots)
        both = arm_report(rows_by_split, X_both, task, args.boots)
        incremental = {}
        for kind in KINDS:
            incremental[kind] = paired_net_bootstrap(
                rows_by_split["confirm"],
                prob["models"][kind]["confirm_mask"],
                both["models"][kind]["confirm_mask"],
                n_boot=args.boots,
                seed=17,
            )
        report["data"][cell] = {
            "task": task,
            "n": {split: len(rows) for split, rows in rows_by_split.items()},
            "n_groups": {
                split: len({row["group_id"] for row in rows})
                for split, rows in rows_by_split.items()
            },
            "cache_paths": {
                split: cache_path(cell, split).relative_to(ROOT).as_posix()
                for split in ("train", "dev", "confirm")
            },
            "label_checks": checks,
            "n_features": {
                "prob": int(X_prob["train"].shape[1]),
                "text": int(X_text["train"].shape[1]),
                "both": int(X_both["train"].shape[1]),
            },
            "feature_names": {
                "prob": ["p", "abs_p_minus_0.5", "entropy"],
                "text": FEATURE_NAMES[task],
                "both": ["p", "abs_p_minus_0.5", "entropy"] + FEATURE_NAMES[task],
            },
            "delta_counts": {
                split: {
                    "repair": int(np.sum(delta(rows, task) == 1)),
                    "unchanged": int(np.sum(delta(rows, task) == 0)),
                    "regression": int(np.sum(delta(rows, task) == -1)),
                }
                for split, rows in rows_by_split.items()
            },
            "arms": {"prob": prob, "text": text, "both": both},
            "baselines_confirm": confirm_baselines(rows_by_split["confirm"], task),
            "incremental_signal": {
                "comparison": "both_minus_prob",
                "metric": "confirm cost-adjusted net utility, paired group bootstrap",
                "by_model": incremental,
                "note": "text-only is descriptive; the inferential comparison is prob vs prob+text within the same model class",
            },
        }

    report["scope_complete"] = set(cells) == set(CELL_SPECS)
    if args.smoke:
        report["status"] = "smoke_passed" if report["scope_complete"] else "smoke_partial"
    elif report["scope_complete"]:
        report["status"] = "passed"
    else:
        report["status"] = "partial"

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
