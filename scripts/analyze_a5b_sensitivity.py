#!/usr/bin/env python3
"""A5-B sensitivity: exact group sign-flip, Laya truncation subset, B5 dual head.

Reads existing caches/features; no NOUL/CHOICE model calls. All thresholds are
selected on dev and confirm is evaluated once. Confirm was inspected in A5, so
everything here is post-hoc/exploratory.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_feature_incremental as F  # noqa: E402
import analyze_signed_utility as S  # noqa: E402
from analyze_utility_text_features import join_text, load_text_rows, paired_net_bootstrap  # noqa: E402
from evolution.revision import (  # noqa: E402
    CELL_SPECS,
    assert_labels,
    choice_correct,
    load_rows,
    noul_correct,
)


def git_sha():
    import subprocess

    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except Exception:
        return None


def signflip_p(rows, mask_a, mask_b, max_exact=20, n_mc=100_000, seed=17):
    """One-sided exact/Monte-Carlo group sign-flip p for raw utility b - a."""
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["group_id"], []).append(i)
    contrib = []
    for g, idx in by.items():
        d = np.asarray([int(bool(rows[i]["switch_correct"])) - int(noul_correct(rows[i])) for i in idx])
        c = float(np.sum(d * np.asarray(mask_b, int)[idx]) - np.sum(d * np.asarray(mask_a, int)[idx]))
        if abs(c) > 1e-12:
            contrib.append(c)
    obs = float(sum(contrib))
    k = len(contrib)
    if k == 0:
        return {"p_one_sided": 1.0, "n_nonzero_groups": 0, "observed": 0.0, "method": "none"}
    if k <= max_exact:
        total = 0
        hits = 0
        for signs in itertools.product((1, -1), repeat=k):
            total += 1
            if sum(s * c for s, c in zip(signs, contrib)) >= obs - 1e-12:
                hits += 1
        return {"p_one_sided": hits / total, "n_nonzero_groups": k, "observed": obs, "method": "exact"}
    rng = np.random.RandomState(seed)
    hits = 0
    for _ in range(n_mc):
        signs = rng.choice((-1.0, 1.0), size=k)
        if float(np.dot(signs, contrib)) >= obs - 1e-12:
            hits += 1
    return {"p_one_sided": (hits + 1) / (n_mc + 1), "n_nonzero_groups": k, "observed": obs, "method": "monte_carlo"}


def exact_section(base_json, cells, boots):
    out = {}
    for cell in cells:
        rows = load_rows(cell, "confirm")
        v = base_json["data"][cell]
        for key, r in v["incremental_signal"]["by_arm_model"].items():
            if r.get("effectively_degenerate"):
                continue
            kind = key.rsplit("_", 1)[1]
            mask_a = np.asarray(v["arms"]["B0"][kind]["confirm_mask"], bool)
            arm = key.split("_minus_")[0]
            mask_b = np.asarray(v["arms"][arm][kind]["confirm_mask"], bool)
            p = signflip_p(rows, mask_a, mask_b)
            out[f"{cell}/{key}"] = p
    return out


def subset_b3(cell, feature_dir):
    rows_full = {s: load_rows(cell, s) for s in ("train", "dev", "confirm")}
    task = CELL_SPECS[cell]["task"]
    H, rows = {}, {}
    for s in rows_full:
        X, err, trunc = F.load_hidden(feature_dir, cell, s, rows_full[s], CELL_SPECS[cell]["model"])
        if err:
            return {"status": f"blocked:{err}"}
        keep = ~trunc
        rows[s] = [r for r, k in zip(rows_full[s], keep) if k]
        H[s] = X[keep]
    sp = F.spline_fit([float(r["noul_p"]) for r in rows["train"]])
    B0 = F.base_matrix(rows, sp)
    n_comp = min(16, len(rows["train"]) - 1, H["train"].shape[1])
    pca = F.PCA(n_components=n_comp, random_state=17)
    Z = pca.fit_transform(H["train"])
    B3 = {"train": np.hstack([B0["train"], Z])}
    for s in ("dev", "confirm"):
        B3[s] = np.hstack([B0[s], pca.transform(H[s])])
    y = np.asarray([int(choice_correct(r, task)) - int(noul_correct(r)) for r in rows["train"]])
    groups = np.asarray([r["group_id"] for r in rows["train"]])
    oof = {
        "B0": {k: F.fold_local_scores(rows["train"], None, None, "B0", task, y, groups, k) for k in F.KINDS},
        "B3": {k: F.fold_local_scores(rows["train"], None, H["train"], "B3", task, y, groups, k) for k in F.KINDS},
    }
    B0r = F.arm_report(rows, B0, task, 5000, oof_override=oof["B0"])
    B3r = F.arm_report(rows, B3, task, 5000, oof_override=oof["B3"])
    incremental = {}
    for k in F.KINDS:
        r = paired_net_bootstrap(
            rows["confirm"], B0r[k]["confirm_mask"], B3r[k]["confirm_mask"], n_boot=5000, seed=17
        )
        r["exact_signflip"] = signflip_p(
            rows["confirm"], B0r[k]["confirm_mask"], B3r[k]["confirm_mask"]
        )
        incremental[f"B3_minus_B0_{k}"] = r
    return {
        "status": "ok",
        "n": {s: len(r) for s, r in rows.items()},
        "n_groups": {s: len({x["group_id"] for x in r}) for s, r in rows.items()},
        "B0": B0r,
        "B3": B3r,
        "incremental": incremental,
    }


def b5_fold_oof(rows, texts, arm, y, groups):
    from sklearn.model_selection import StratifiedGroupKFold

    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=17)
    oof = np.zeros(len(y))
    for tr, va in cv.split(np.zeros(len(y)), y, groups):
        p = np.asarray([[float(r["noul_p"])] for r in rows])
        sp = F.spline_fit(p[tr, 0])
        base_tr = np.hstack([p[tr], np.abs(p[tr] - 0.5),
                             -(p[tr] * np.log(np.clip(p[tr], 1e-6, 1)) +
                               (1 - p[tr]) * np.log(np.clip(1 - p[tr], 1e-6, 1))),
                             sp.transform(p[tr, 0].reshape(-1, 1))])
        base_va = np.hstack([p[va], np.abs(p[va] - 0.5),
                             -(p[va] * np.log(np.clip(p[va], 1e-6, 1)) +
                               (1 - p[va]) * np.log(np.clip(1 - p[va], 1e-6, 1))),
                             sp.transform(p[va, 0].reshape(-1, 1))])
        if arm == "B0":
            Xtr, Xva = base_tr, base_va
        else:
            sem, _, _ = F.fit_svd([texts[i] for i in tr], [[texts[i] for i in va]])
            Xtr, Xva = np.hstack([base_tr, sem[0]]), np.hstack([base_va, sem[1]])
        probs = []
        for cls in (1, -1):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
            m.fit(Xtr, (y[tr] == cls).astype(int))
            probs.append(m.predict_proba(Xva)[:, 1])
        oof[va] = probs[0] - probs[1]
    return oof


def dual_scores(Xtr, ytr, groups, Xs, oof_override=None):
    """OOF/full dual-head scores; returns (oof_scores, full_scores, meta)."""
    pos = int(np.sum(ytr == 1))
    neg = int(np.sum(ytr == -1))
    if pos < 5 or neg < 5:
        return None, None, {"status": "not_identifiable", "pos": pos, "neg": neg}
    oof = oof_override if oof_override is not None else np.zeros(len(ytr))
    if oof_override is None:
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=17)
        for tr, te in cv.split(Xtr, ytr, groups):
            probs = []
            for cls in (1, -1):
                m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
                m.fit(Xtr[tr], (ytr[tr] == cls).astype(int))
                probs.append(m.predict_proba(Xtr[te])[:, 1])
            oof[te] = probs[0] - probs[1]
    full = []
    for X in Xs:
        probs = []
        for cls in (1, -1):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
            m.fit(Xtr, (ytr == cls).astype(int))
            probs.append(m.predict_proba(X)[:, 1])
        full.append(probs[0] - probs[1])
    return oof, full, {"status": "ok", "pos": pos, "neg": neg}


def b5_cell(cell, boots):
    spec = CELL_SPECS[cell]
    task = spec["task"]
    rows = {s: load_rows(cell, s) for s in ("train", "dev", "confirm")}
    for s, r in rows.items():
        assert_labels(r, task)
    texts = {s: join_text(rows[s], load_text_rows(task, s)) for s in rows}
    sp = F.spline_fit([float(r["noul_p"]) for r in rows["train"]])
    B0 = F.base_matrix(rows, sp)
    sem, _, _ = F.fit_svd(texts["train"], [texts["dev"], texts["confirm"]])
    B2 = {s: np.hstack([B0[s], sem[i]]) for i, s in enumerate(("train", "dev", "confirm"))}
    ytr = np.asarray([int(choice_correct(r, task)) - int(noul_correct(r)) for r in rows["train"]])
    groups = np.asarray([r["group_id"] for r in rows["train"]])
    out = {"status": "ok", "arms": {}}
    for name, X in (("B0", B0), ("B0+B2", B2)):
        pos = int(np.sum(ytr == 1))
        neg = int(np.sum(ytr == -1))
        if pos < 5 or neg < 5:
            out["arms"][name] = {"status": "not_identifiable", "pos": pos, "neg": neg}
            continue
        oof_override = b5_fold_oof(rows["train"], texts["train"], name, ytr, groups)
        oof, full, meta = dual_scores(
            X["train"], ytr, groups, [X["dev"], X["confirm"]], oof_override=oof_override
        )
        if oof is None:
            out["arms"][name] = meta
            continue
        rho = float(spearmanr(oof, ytr).statistic) if len(set(ytr.tolist())) > 1 else None
        oof_ci = None
        if rho is not None and np.isfinite(rho):
            oof_ci = S.bootstrap_spearman(ytr, oof, groups, n_boot=min(boots, 2000))
        au_pos = roc_auc_score((ytr == 1).astype(int), oof) if 0 < int((ytr == 1).sum()) < len(ytr) else None
        au_neg = roc_auc_score((ytr == -1).astype(int), -oof) if 0 < int((ytr == -1).sum()) < len(ytr) else None
        threshold, dev_net = S.select_threshold(rows["dev"], full[0])
        mask = full[1] >= threshold
        net = S.net_utility(rows["confirm"], mask)
        net.update(S.bootstrap_net_cis(rows["confirm"], mask, n_boot=boots))
        out["arms"][name] = {
            "status": "ok", "pos": meta["pos"], "neg": meta["neg"],
            "oof_spearman": None if rho is None or not np.isfinite(rho) else round(rho, 4),
            "oof_spearman_ci95": oof_ci,
            "auroc_pos": None if au_pos is None else round(float(au_pos), 4),
            "auroc_neg": None if au_neg is None else round(float(au_neg), 4),
            "dev_t": None if threshold is None or not np.isfinite(threshold) else round(float(threshold), 6),
            "dev_net": dev_net, "confirm_net": net,
            "confirm_mask": [bool(x) for x in mask.tolist()],
            "n_switched": int(mask.sum()),
            "degenerate_mask": int(mask.sum()) in (0, len(mask)),
        }
    base_arm = out["arms"].get("B0", {})
    if base_arm.get("status") == "ok" and "B0+B2" in out["arms"] and out["arms"]["B0+B2"].get("status") == "ok":
        arm = out["arms"]["B0+B2"]
        r = paired_net_bootstrap(
            rows["confirm"], base_arm["confirm_mask"], arm["confirm_mask"], n_boot=boots, seed=17
        )
        r["exact_signflip"] = signflip_p(rows["confirm"], base_arm["confirm_mask"], arm["confirm_mask"])
        r["dev_ge_B0"] = arm["dev_net"]["cost"] >= base_arm["dev_net"]["cost"]
        r["oof_ci_excludes_zero"] = bool(
            arm["oof_spearman_ci95"] and (
                arm["oof_spearman_ci95"][0] > 0 or arm["oof_spearman_ci95"][1] < 0
            )
        )
        r["acceptance"] = bool(
            r["excludes_zero"] and r["exact_signflip"]["p_one_sided"] < 0.05
            and r["oof_ci_excludes_zero"] and r["dev_ge_B0"]
            and not r.get("effectively_degenerate")
            and not arm.get("degenerate_mask") and not base_arm.get("degenerate_mask")
        )
        out["incremental"] = {"B0+B2_minus_B0": r}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    base_path = ROOT / "results" / "v4_1" / "final" / "feature_incremental.json"
    base = json.loads(base_path.read_text(encoding="utf-8"))
    feature_dir = ROOT / "results" / "v4_1" / "features" if not args.smoke else ROOT / "results" / "v4_1" / "revision" / "smoke" / "features"
    out_path = Path(args.out) if args.out else (
        ROOT / "results" / "v4_1" / "revision" / "smoke" / "a5b_sensitivity.json"
        if args.smoke else ROOT / "results" / "v4_1" / "final" / "a5b_sensitivity.json"
    )
    cells = ["findver_laya"] if args.smoke else list(CELL_SPECS)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repo_commit": git_sha(),
        "analysis_script": "scripts/analyze_a5b_sensitivity.py",
        "analysis_type": "post-hoc_exploratory",
        "confirm_inspected": True,
        "model_calls": 0,
        "additional_noul_choice_calls": 0,
        "input_encoder_forwards_note": "hidden-state extraction forwards are recorded in the model manifests; no task calls",
        "smoke": bool(args.smoke),
        "boots": 5000,
        "seed": 17,
        "status": "smoke" if args.smoke else "passed",
        "exact_signflip": exact_section(base, cells, 5000),
        "b3_subset": {"code_laya": subset_b3("code_laya", ROOT / "results" / "v4_1" / "features")},
        "b5": {},
    }
    for cell in cells:
        report["b5"][cell] = b5_cell(cell, 5000)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
