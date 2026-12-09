#!/usr/bin/env python3
"""A5-B: feature incremental value for signed CHOICE-minus-NOUL utility.

Arms:
  B0  p, |p-0.5|, entropy + fixed spline on p (nonlinear p-only baseline)
  B1  B0 + deployable structure/lexical features
  B2  B0 + train-fitted TF-IDF -> SVD(16) lexical semantic features
  B3  B0 + frozen input hidden-state PCA(16), both models
  B5  rescue/harm dual head: not_run in this round (protocol amended)

Grouped OOF on train -> dev threshold -> one confirm report. Confirm was already
inspected in A5, so all results are post-hoc/exploratory.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_signed_utility as S  # noqa: E402
from analyze_utility_text_features import (  # noqa: E402
    ADAPTERS,
    assert_disjoint_groups,
    fit_full,
    join_text,
    load_text_rows,
    paired_net_bootstrap,
)
from evolution.revision import (  # noqa: E402
    CELL_SPECS,
    assert_labels,
    choice_correct,
    load_rows,
    noul_correct,
)

KINDS = ("logreg3", "ridge")
POSITIVE = {"code": "vulnerable", "findver": "supported"}


def git_sha():
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except Exception:
        return None


def code_extra(text: str) -> list[float]:
    lines = text.splitlines()
    n = max(1, len(lines))
    comment = sum(1 for ln in lines if ln.strip().startswith(("//", "/*", "*")))
    depth = mx = 0
    for ch in text:
        if ch == "{":
            depth += 1
            mx = max(mx, depth)
        elif ch == "}":
            depth = max(0, depth - 1)
    tokens = re.findall(r"[A-Za-z_]\w*|[^\sA-Za-z0-9_]", text)
    idents = sum(1 for t in tokens if re.match(r"[A-Za-z_]\w*", t))
    keywords = len(re.findall(r"\b(if|else|for|while|switch|case|catch|return|goto)\b", text))
    return [
        float(text.count(";")),
        float(text.count("(")),
        float(keywords),
        float(mx),
        float(idents),
        float(comment) / n,
        float(len(set(tokens))) / max(1, len(tokens)),
    ]


def findver_extra(text: str) -> list[float]:
    body = text.split("Evidence:", 1)
    claim = body[0].replace("Claim:", "", 1).strip()
    evidence = body[1].strip() if len(body) == 2 else ""
    cw = re.findall(r"[A-Za-z0-9']+", claim.lower())
    ew = re.findall(r"[A-Za-z0-9']+", evidence.lower())
    cs, es = set(cw), set(ew)
    inter = len(cs & es)
    union = len(cs | es) or 1
    neg = len(re.findall(r"\b(not|no|never|none|without|fails?|denies|denied)\b", (claim + " " + evidence).lower()))
    nums = len(re.findall(r"\b\d+(?:\.\d+)?\b", claim + " " + evidence))
    return [
        float(inter) / union,
        float(inter) / max(1, len(cs)),
        float(len(cw)) / max(1, len(ew)),
        float(neg),
        float(nums),
    ]


def build_features(task: str, texts: list[str]) -> np.ndarray:
    if task == "code":
        from analyze_utility_text_features import code_features

        return np.asarray([code_features(t) + code_extra(t) for t in texts], dtype=float)
    from analyze_utility_text_features import findver_features

    return np.asarray([findver_features(t) + findver_extra(t) for t in texts], dtype=float)


def spline_fit(p_train):
    sp = SplineTransformer(n_knots=5, degree=3, include_bias=False)
    sp.fit(np.asarray(p_train).reshape(-1, 1))
    return sp


def base_matrix(rows_by_split, sp):
    out = {}
    for s, rows in rows_by_split.items():
        p = np.asarray([[float(r["noul_p"])] for r in rows])
        absd = np.abs(p - 0.5)
        ent = -(p * np.log(np.clip(p, 1e-6, 1)) + (1 - p) * np.log(np.clip(1 - p, 1e-6, 1)))
        out[s] = np.hstack([p, absd, ent, sp.transform(p)])
    return out


def fit_svd(train_texts, others, dim=16):
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=300, min_df=1, sublinear_tf=True)
    Xtr = vec.fit_transform(train_texts)
    n = min(dim, Xtr.shape[1] - 1, len(train_texts) - 1)
    svd = TruncatedSVD(n_components=n, random_state=17)
    Ztr = svd.fit_transform(Xtr)
    return [Ztr] + [svd.transform(vec.transform(t)) for t in others], n, bool(svd.explained_variance_ratio_.sum())


def load_hidden(feature_dir: Path, cell: str, split: str, rows: list, model_name: str):
    p = feature_dir / f"{model_name}_hidden_{cell}_{split}.npz"
    if not p.exists():
        return None, f"missing {p.name}", None
    with np.load(p, allow_pickle=True) as d:
        keys = [str(x) for x in d["keys"].tolist()]
        want = [r["key"] for r in rows]
        if keys != want:
            return None, f"key order mismatch in {p.name}", None
        if [str(x) for x in d["groups"].tolist()] != [r["group_id"] for r in rows]:
            return None, f"group mismatch in {p.name}", None
        if [bool(x) for x in d["gold"].tolist()] != [bool(r["gold"]) for r in rows]:
            return None, f"gold mismatch in {p.name}", None
        if not np.allclose(np.asarray(d["noul_p"], float), [float(r["noul_p"]) for r in rows]):
            return None, f"noul_p mismatch in {p.name}", None
        X = np.hstack([d["first_last"], d["mean_last"], d["first_mid"], d["mean_mid"]]).astype(float)
        trunc = d["truncated"].astype(bool) if "truncated" in d else (
            ~d["valid"].astype(bool) if "valid" in d else np.zeros(len(rows), dtype=bool)
        )
        if "hidden" in d and int(np.asarray(d["hidden"]).reshape(-1)[0]) != X.shape[1] // 4:
            return None, f"hidden-size mismatch in {p.name}", None
    if not np.all(np.isfinite(X)):
        return None, f"non-finite values in {p.name}", None
    return X, None, trunc


def policy_macro_f1(rows, mask, task):
    pos = POSITIVE[task]
    y_true, y_pred = [], []
    for r, m in zip(rows, mask):
        y_true.append(bool(r["gold"]))
        if m:
            y_pred.append(str(r["switch_choice"]) == pos)
        else:
            y_pred.append(bool(r["gold"]) if noul_correct(r) else not bool(r["gold"]))
    return float(f1_score(y_true, y_pred, average="macro"))


def fold_local_scores(rows, texts, hidden, arm, task, y, groups, kind):
    """Strict OOF: fit spline/SVD/PCA inside each training fold only."""
    from sklearn.model_selection import GroupKFold

    gkf = GroupKFold(n_splits=3)
    scores = np.zeros(len(y), dtype=float)
    Xtext = build_features(task, texts) if arm == "B1" else None
    p_all = np.asarray([[float(r["noul_p"])] for r in rows])
    for tr, va in gkf.split(np.zeros(len(y)), y, groups):
        p = p_all
        sp = spline_fit(p[tr, 0])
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
        elif arm == "B1":
            Xtr, Xva = np.hstack([base_tr, Xtext[tr]]), np.hstack([base_va, Xtext[va]])
        elif arm == "B2":
            sem, _, _ = fit_svd([texts[i] for i in tr], [[texts[i] for i in va]])
            Xtr, Xva = np.hstack([base_tr, sem[0]]), np.hstack([base_va, sem[1]])
        elif arm == "B3":
            n_comp = min(16, len(tr) - 1, hidden.shape[1])
            pca = PCA(n_components=n_comp, random_state=17)
            Ztr = pca.fit_transform(hidden[tr])
            Xtr, Xva = np.hstack([base_tr, Ztr]), np.hstack([base_va, pca.transform(hidden[va])])
        else:
            raise ValueError(arm)
        model = fit_full(Xtr, y[tr], kind)
        scores[va] = model(Xva)
    return scores


def arm_report(rows_by_split, X_by_split, task, boots, oof_override=None):
    train, dev, confirm = rows_by_split["train"], rows_by_split["dev"], rows_by_split["confirm"]
    ytr = np.asarray([int(choice_correct(r, task)) - int(noul_correct(r)) for r in train], dtype=int)
    groups = np.asarray([r["group_id"] for r in train])
    S.RNG = np.random.RandomState(17)
    models = {}
    for kind in KINDS:
        scores = (oof_override or {}).get(kind)
        if scores is None:
            scores = S.oof_scores(X_by_split["train"], ytr, groups, kind)
        rho = float(spearmanr(scores, ytr).statistic) if len(set(ytr.tolist())) > 1 else None
        oof_rho = round(rho, 4) if rho is not None and np.isfinite(rho) else None
        oof_ci = None
        if oof_rho is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                oof_ci = S.bootstrap_spearman(ytr, scores, groups, n_boot=min(boots, 2000))
        repair = S.safe_auroc((ytr == 1).astype(int), scores) if 0 < int((ytr == 1).sum()) < len(ytr) else None
        regression = S.safe_auroc((ytr == -1).astype(int), -scores) if 0 < int((ytr == -1).sum()) < len(ytr) else None
        score_fn = fit_full(X_by_split["train"], ytr, kind)
        threshold, dev_net = S.select_threshold(dev, score_fn(X_by_split["dev"]))
        mask = score_fn(X_by_split["confirm"]) >= threshold
        conf_net = S.net_utility(confirm, mask)
        conf_net.update(S.bootstrap_net_cis(confirm, mask, n_boot=boots))
        sw = int(np.sum(mask))
        macro = policy_macro_f1(confirm, mask, task)
        models[kind] = {
            "oof_spearman": oof_rho,
            "oof_spearman_ci95": oof_ci,
            "repair_auroc": repair,
            "regression_auroc": regression,
            "dev_t": None if threshold is None or not np.isfinite(threshold) else round(float(threshold), 6),
            "dev_net": dev_net,
            "confirm_net": conf_net,
            "confirm_mask": [bool(x) for x in mask.tolist()],
            "n_switched": sw,
            "arm_never_switches": sw == 0,
            "macro_f1": round(macro, 4),
            "j_policy": round(macro - 0.05 * (sw / max(1, len(confirm))), 4),
            "j_signed": conf_net["cost"],
            "degenerate_mask": sw == 0 or sw == len(confirm),
            "evidence_valid": 0 < sw < len(confirm),
        }
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="all")
    ap.add_argument("--boots", type=int, default=5000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--feature-dir", default=None)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cells = list(CELL_SPECS) if args.cells == "all" else [c.strip() for c in args.cells.split(",") if c.strip()]
    unknown = [c for c in cells if c not in CELL_SPECS]
    if unknown:
        raise SystemExit(f"unknown cells: {unknown}")
    feature_dir = Path(args.feature_dir).resolve() if args.feature_dir else (
        ROOT / "results" / "v4_1" / "revision" / "smoke" / "features"
        if args.smoke
        else ROOT / "results" / "v4_1" / "features"
    )
    try:
        feature_rel = feature_dir.relative_to(ROOT).as_posix()
    except ValueError:
        feature_rel = str(feature_dir)
    out = Path(args.out) if args.out else (
        ROOT / "results" / "v4_1" / "revision" / "smoke" / "feature_incremental.json"
        if args.smoke
        else ROOT / "results" / "v4_1" / "final" / "feature_incremental.json"
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repo_commit": git_sha(),
        "protocol": "v4.1-revision-a5b",
        "experiment": "A5-B feature incremental value",
        "analysis_type": "post-hoc_exploratory",
        "confirm_inspected": True,
        "model_calls": 0,
        "additional_noul_choice_calls": 0,
        "input_encoder_forwards_note": "hidden-state extraction forwards are recorded in the model manifests; no task calls",
        "boots": args.boots,
        "feature_dir": feature_rel,
        "arms_planned": ["B0", "B1", "B2", "B3"],
        "B5_status": "not_run (target-design control deferred; protocol amended before full run)",
        "arm_status": {"B0": "available", "B1": "available", "B2": "available", "B3": "per-cell", "B5": "not_run"},
        "data": {},
    }
    b3_expected = list(cells)
    b3_ok = []
    for cell in cells:
        spec = CELL_SPECS[cell]
        task = spec["task"]
        rows_by_split = {s: load_rows(cell, s) for s in ("train", "dev", "confirm")}
        if args.max_rows:
            rows_by_split = {s: r[: args.max_rows] for s, r in rows_by_split.items()}
        assert_disjoint_groups(rows_by_split)
        for s, rows in rows_by_split.items():
            chk = assert_labels(rows, task)
            if chk["unknown"] or chk["missing_switch_correct"] or chk["mismatch"]:
                raise ValueError(f"{cell}/{s} labels: {chk}")
        texts = {s: join_text(rows_by_split[s], load_text_rows(task, s)) for s in rows_by_split}
        sp = spline_fit([float(r["noul_p"]) for r in rows_by_split["train"]])
        B0 = base_matrix(rows_by_split, sp)
        B1 = {s: np.hstack([B0[s], build_features(task, texts[s])]) for s in B0}
        sem, svd_dim, _ = fit_svd(texts["train"], [texts["dev"], texts["confirm"]])
        B2 = {s: np.hstack([B0[s], sem[i]]) for i, s in enumerate(("train", "dev", "confirm"))}
        arms = {"B0": B0, "B1": B1, "B2": B2}
        b3_status = "not_applicable"
        pca_dim = 0
        n_bad = 0
        hidden_map = {}
        if cell in b3_expected:
            model_name = spec["model"]
            H = {s: None for s in rows_by_split}
            trunc = {}
            err = None
            for s in rows_by_split:
                H[s], err, trunc[s] = load_hidden(feature_dir, cell, s, rows_by_split[s], model_name)
                if err:
                    break
            if err:
                b3_status = f"blocked:{err}"
            else:
                n_comp = min(16, len(H["train"]) - 1, H["train"].shape[1])
                pca = PCA(n_components=n_comp, random_state=17)
                Ztr = pca.fit_transform(H["train"])
                B3 = {"train": np.hstack([B0["train"], Ztr])}
                for s in ("dev", "confirm"):
                    B3[s] = np.hstack([B0[s], pca.transform(H[s])])
                arms["B3"] = B3
                hidden_map["B3"] = H["train"]
                n_bad = int(sum(int(v.sum()) for v in trunc.values()))
                pca_dim = n_comp
                b3_status = f"available:{n_comp}pca;truncated={n_bad}"
                b3_ok.append(cell)
        ytr = np.asarray([int(choice_correct(r, task)) - int(noul_correct(r)) for r in rows_by_split["train"]], dtype=int)
        groups = np.asarray([r["group_id"] for r in rows_by_split["train"]])
        oof_map = {
            a: {
                k: fold_local_scores(
                    rows_by_split["train"], texts["train"], hidden_map.get(a), a, task, ytr, groups, k
                ) for k in KINDS
            } for a in arms
        }
        reports = {a: arm_report(rows_by_split, X, task, args.boots, oof_override=oof_map[a]) for a, X in arms.items()}
        incremental = {}
        for kind in KINDS:
            for arm in ("B1", "B2", "B3"):
                if arm not in reports:
                    continue
                r = paired_net_bootstrap(
                    rows_by_split["confirm"],
                    reports["B0"][kind]["confirm_mask"],
                    reports[arm][kind]["confirm_mask"],
                    n_boot=args.boots, seed=17,
                )
                if reports["B0"][kind]["confirm_mask"] == reports[arm][kind]["confirm_mask"]:
                    r["degenerate_pair"] = True
                    r["excludes_zero"] = False
                if r.get("effectively_degenerate"):
                    r["excludes_zero"] = False
                incremental[f"{arm}_minus_B0_{kind}"] = r
        report["data"][cell] = {
            "task": task,
            "n": {s: len(r) for s, r in rows_by_split.items()},
            "n_groups": {s: len({x["group_id"] for x in r}) for s, r in rows_by_split.items()},
            "b3_status": b3_status,
            "n_features": {a: int(v["train"].shape[1]) for a, v in arms.items()},
            "feature_meta": {
                "prob": ["p", "abs_p_minus_0.5", "entropy", "spline_p(5 knots, degree 3)"],
                "text_extra": list(build_features(task, texts["train"]).shape),
                "svd_dim": svd_dim,
                "pca_dim": pca_dim,
                "n_truncated_b3": n_bad,
            },
            "arms": reports,
            "incremental_signal": {
                "comparison": "arm_minus_B0",
                "metric": "confirm cost-adjusted net utility, paired group bootstrap",
                "by_arm_model": incremental,
                "multiplicity_note": "exploratory: report intervals; no confirmatory Holm claim because confirm was already inspected",
            },
        }
    report["b3_cells_available"] = b3_ok
    report["status"] = (
        "smoke_passed" if args.smoke and len(b3_ok) == len(b3_expected)
        else ("partial" if len(b3_ok) < len(b3_expected) else ("smoke_passed" if args.smoke else "passed"))
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
