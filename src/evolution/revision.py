"""Revision baselines for the EACL 2027 SRW paper (cache replay only).

This module implements the deterministic, zero-model-call analyses required by
REVISION_TASKS.md A1-A3:

* A1: CHOICE-only single-call baseline and the train-selected best fixed
  single action, with its comparison against the existing GA runs.
* A2: the reviewer's 22-point threshold grid (21 bands + never-switch).
* A3: exhaustive enumeration of the band policy class over observed Noul
  probabilities (up to 1,830 non-empty intervals + never-switch).

All policies are scored with the same objective as the GA/ES runs:
``J = macro_f1 - 0.05 * (calls_per_row - 1)``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

from .fitness import clean_p, evaluate
from .genome import CascadeGenome

ROOT = Path(__file__).resolve().parents[2]
LAM = 0.05
PRIMARY = "macro_f1"

CELL_SPECS = {
    "code_laya": {"task": "code", "cache_task": "codexglue_defect", "model": "laya"},
    "code_vela": {"task": "code", "cache_task": "codexglue_defect", "model": "vela"},
    "findver_laya": {"task": "findver", "cache_task": "findver", "model": "laya"},
    "findver_vela": {"task": "findver", "cache_task": "findver", "model": "vela"},
}

SPLIT_NAMES = {"train": "search_train", "dev": "search_dev", "confirm": "confirm"}
SPLIT_TEMPLATES = {
    "train": "results/v4/evolution/cache_train_{cell}.json",
    "dev": "results/v4/evolution/cache_{cell}.json",
    "confirm": "results/v4/evolution/cache_confirm_{cell}.json",
}

CHOICE_LABELS = {
    "code": {"secure": 0, "vulnerable": 1},
    "findver": {"not_supported": 0, "supported": 1},
}

GRID_VALUES = (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0)


def cache_path(cell: str, split: str, root: Path | None = None) -> Path:
    if cell not in CELL_SPECS:
        raise ValueError(f"unknown cell {cell!r}")
    if split not in SPLIT_TEMPLATES:
        raise ValueError(f"unknown split {split!r}")
    base = Path(root) if root is not None else ROOT
    return base / SPLIT_TEMPLATES[split].format(cell=cell)


def load_cache(cell: str, split: str, root: Path | None = None) -> dict:
    spec = CELL_SPECS[cell]
    path = cache_path(cell, split, root=root)
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = SPLIT_NAMES[split]
    if data.get("split") != expected:
        raise ValueError(f"{path}: split {data.get('split')!r} != {expected!r}")
    if data.get("task") != spec["cache_task"]:
        raise ValueError(f"{path}: task {data.get('task')!r} != {spec['cache_task']!r}")
    if data.get("model") != spec["model"]:
        raise ValueError(f"{path}: model {data.get('model')!r} != {spec['model']!r}")
    rows = data.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: missing/empty rows")
    for i, row in enumerate(rows):
        if not isinstance(row.get("gold"), bool):
            raise ValueError(f"{path}: row {i} has non-bool gold {row.get('gold')!r}")
    return data


def load_rows(cell: str, split: str, root: Path | None = None) -> list:
    return load_cache(cell, split, root=root)["rows"]


def _normalise_choice(value) -> str | None:
    if value is None:
        return None
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def choice_label(row: dict, task: str) -> int | None:
    """Map a Choice verdict to a binary label, or None when unusable."""
    if task not in CHOICE_LABELS:
        raise ValueError(f"unknown task {task!r}")
    return CHOICE_LABELS[task].get(_normalise_choice(row.get("switch_choice")))


def noul_correct(row: dict) -> bool:
    p = clean_p(row.get("noul_p"))
    if p is None:
        return False
    return (p >= 0.5) == bool(row["gold"])


def choice_correct(row: dict, task: str) -> bool:
    pred = choice_label(row, task)
    if pred is None:
        return False
    return pred == int(bool(row["gold"]))


def label_check(rows: Sequence[dict], task: str) -> dict:
    """Check the direct switch_choice mapping against cached switch_correct.

    A mapping mismatch is a bug and must stop the run. Unknown Choice labels and
    missing/non-bool switch_correct are recorded; unknown labels count as wrong
    predictions downstream, as required by the frozen protocol.
    """
    unknown = 0
    mismatch = 0
    missing_switch_correct = 0
    for row in rows:
        pred = choice_label(row, task)
        if pred is None:
            unknown += 1
            continue
        actual = row.get("switch_correct")
        if not isinstance(actual, bool):
            missing_switch_correct += 1
            continue
        expected = pred == int(bool(row["gold"]))
        if expected != actual:
            mismatch += 1
    return {
        "n": len(rows),
        "unknown": unknown,
        "mismatch": mismatch,
        "missing_switch_correct": missing_switch_correct,
    }


def assert_labels(rows: Sequence[dict], task: str) -> dict:
    check = label_check(rows, task)
    if check["mismatch"]:
        raise ValueError(f"Choice label mapping mismatch: {check}")
    return check


def metrics_from_correct(rows: Sequence[dict], correct: Sequence[bool]) -> dict:
    """Binary macro-F1 / accuracy / balanced accuracy from per-row correctness."""
    if len(rows) != len(correct):
        raise ValueError("rows and correct must have the same length")
    n = len(rows)
    if n == 0:
        raise ValueError("empty rows")
    tp = tn = fp = fn = 0
    for row, ok in zip(rows, correct):
        ok = bool(ok)
        gold = bool(row["gold"])
        if ok and gold:
            tp += 1
        elif ok and not gold:
            tn += 1
        elif not ok and gold:
            fn += 1
        else:
            fp += 1
    f1_pos = 2 * tp / max(2 * tp + fp + fn, 1)
    f1_neg = 2 * tn / max(2 * tn + fn + fp, 1)
    macro_f1 = (f1_pos + f1_neg) / 2
    accuracy = (tp + tn) / n
    balanced = ((tp / max(tp + fn, 1)) + (tn / max(tn + fp, 1))) / 2
    return {
        "n": n,
        "n_positive": sum(1 for row in rows if bool(row["gold"])),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "balanced_accuracy": round(balanced, 4),
    }


def fixed_action_metrics(
    rows: Sequence[dict], action: str, task: str, calls: float = 1.0
) -> dict:
    if action == "noul":
        correct = [noul_correct(row) for row in rows]
        n_missing = sum(1 for row in rows if clean_p(row.get("noul_p")) is None)
    elif action == "choice":
        correct = [choice_correct(row, task) for row in rows]
        n_missing = sum(1 for row in rows if choice_label(row, task) is None)
    else:
        raise ValueError(f"unknown fixed action {action!r}")
    out = metrics_from_correct(rows, correct)
    out.update(
        {
            "action": action,
            "calls_per_row": float(calls),
            "n_missing": n_missing,
            "switches": 0,
            "switches_per_row": 0.0,
            "scalar": round(out["macro_f1"] - LAM * (float(calls) - 1.0), 4),
        }
    )
    return out


def best_fixed_single(rows: Sequence[dict], task: str) -> dict:
    """Descriptive comparison of NOUL-only and CHOICE-only at one call each."""
    noul = fixed_action_metrics(rows, "noul", task, calls=1.0)
    choice = fixed_action_metrics(rows, "choice", task, calls=1.0)
    tie = (noul["macro_f1"], noul["accuracy"]) == (choice["macro_f1"], choice["accuracy"])
    best = max((noul, choice), key=lambda m: (m["macro_f1"], m["accuracy"]))
    return {
        "noul": noul,
        "choice": choice,
        "best": best,
        "best_action": best["action"],
        "tie": tie,
        "tie_policy": "prefer NOUL on an exact macro-F1/accuracy tie",
    }


def _switch_mask(genome: CascadeGenome, rows: Sequence[dict]) -> tuple[bool, ...]:
    g = genome.repaired()
    out = []
    for row in rows:
        p = clean_p(row.get("noul_p"))
        out.append(bool(p is not None and g.use_second and g.lo <= p <= g.hi))
    return tuple(out)


def _switch_count(genome: CascadeGenome, rows: Sequence[dict]) -> int:
    return sum(_switch_mask(genome, rows))


def genome_metrics(genome: CascadeGenome, rows: Sequence[dict]) -> dict:
    g = genome.repaired()
    fit = evaluate(g, rows, lam=LAM, primary=PRIMARY)
    switches = _switch_count(g, rows)
    out = dict(fit)
    out.update(
        {
            "genome": {
                "lo": g.lo,
                "hi": g.hi,
                "use_second": int(g.use_second),
            },
            "never_switch": int(g.use_second) == 0,
            "width": round(g.hi - g.lo, 6),
            "switches": switches,
            "switches_per_row": round(switches / max(len(rows), 1), 4),
        }
    )
    return out


def _tie_key(record: dict) -> tuple:
    return (
        record["scalar"],
        record["macro_f1"],
        record["accuracy"],
        record["calls_per_row"],
        record["switches_per_row"],
    )


def _best_key(record: dict) -> tuple:
    genome = record["genome"]
    return (
        record["scalar"],
        record["macro_f1"],
        record["accuracy"],
        -record["calls_per_row"],
        -record["switches_per_row"],
        int(record.get("never_switch", False)),
        -float(record.get("width", 0.0)),
        -float(genome["hi"]),
        -float(genome["lo"]),
    )


def select_best(records: Iterable[dict]) -> dict:
    records = list(records)
    if not records:
        raise ValueError("no candidate records")
    return max(records, key=_best_key)


def selection_diagnostics(candidates: Sequence[dict], selected: dict) -> dict:
    key = _tie_key(selected)
    tied = [record for record in candidates if _tie_key(record) == key]
    sample = [record["genome"] for record in tied[:10]]
    return {
        "n_tied": len(tied),
        "tied_genomes_sample": sample,
        "tied_sample_truncated": len(tied) > len(sample),
    }


def grid_genomes() -> list[CascadeGenome]:
    """The reviewer's 22-point space: 21 l<h bands plus never-switch."""
    genomes = [
        CascadeGenome(lo=lo, hi=hi, use_second=1)
        for i, lo in enumerate(GRID_VALUES)
        for hi in GRID_VALUES[i + 1 :]
    ]
    genomes.append(CascadeGenome(lo=0.0, hi=0.0, use_second=0))
    return genomes


def band_space_summary(rows: Sequence[dict]) -> dict:
    values = sorted({p for row in rows if (p := clean_p(row.get("noul_p"))) is not None})
    k = len(values)
    return {
        "n_distinct_noul_p": k,
        "n_intervals": k * (k + 1) // 2,
        "n_candidates": k * (k + 1) // 2 + 1,
    }


def exhaustive_band_genomes(rows: Sequence[dict]) -> list[CascadeGenome]:
    """All contiguous bands over distinct observed Noul probabilities + never.

    ``[p_i, p_j]`` with ``i <= j`` includes single-point bands and naturally
    handles duplicate probabilities: a single-point band at a value p switches
    every row whose Noul probability is exactly p.
    """
    values = sorted({p for row in rows if (p := clean_p(row.get("noul_p"))) is not None})
    genomes = [
        CascadeGenome(lo=lo, hi=hi, use_second=1)
        for i, lo in enumerate(values)
        for hi in values[i:]
    ]
    genomes.append(CascadeGenome(lo=0.0, hi=0.0, use_second=0))
    return genomes


def _descriptive_fixed(rows: Sequence[dict], task: str) -> dict:
    best = best_fixed_single(rows, task)
    return {
        "noul_only": fixed_action_metrics(rows, "noul", task, calls=1.0),
        "choice_only": fixed_action_metrics(rows, "choice", task, calls=1.0),
        "descriptive_best_fixed_single": best["best"],
        "descriptive_best_fixed_tie": best["tie"],
        "tie_policy": best["tie_policy"],
    }


def _train_selected_fixed(cell: str, task: str, action: str, root: Path | None) -> dict:
    out = {"action": action}
    for split in ("train", "dev", "confirm"):
        rows = load_rows(cell, split, root=root)
        out[split] = fixed_action_metrics(rows, action, task, calls=1.0)
    return out


def choice_only_report(cells: Sequence[str], root: Path | None = None) -> dict:
    out = {}
    for cell in cells:
        task = CELL_SPECS[cell]["task"]
        splits = {}
        for split in ("train", "dev", "confirm"):
            rows = load_rows(cell, split, root=root)
            check = assert_labels(rows, task)
            noul = fixed_action_metrics(rows, "noul", task, calls=1.0)
            choice = fixed_action_metrics(rows, "choice", task, calls=1.0)
            fixed_switch = genome_metrics(CascadeGenome(lo=0.0, hi=1.0, use_second=1), rows)
            best = best_fixed_single(rows, task)
            splits[split] = {
                "label_check": check,
                "noul_only": noul,
                "choice_only": choice,
                "fixed_switch_cascade": fixed_switch,
                "descriptive_best_fixed_single": best["best"],
                "descriptive_best_fixed_action": best["best_action"],
                "descriptive_best_fixed_tie": best["tie"],
                "tie_policy": best["tie_policy"],
                "choice_minus_noul": {
                    "accuracy": round(choice["accuracy"] - noul["accuracy"], 4),
                    "macro_f1": round(choice["macro_f1"] - noul["macro_f1"], 4),
                },
            }
        train_action = splits["train"]["descriptive_best_fixed_action"]
        ga = _ga_vs_best_fixed(cell, task, train_action, root=root)
        if not ga.get("available"):
            raise ValueError(f"{cell}: GA comparison unavailable: {ga}")
        out[cell] = {
            "task": task,
            "splits": splits,
            "train_selected_best_fixed_action": train_action,
            "train_selected_best_fixed_metrics": _train_selected_fixed(
                cell, task, train_action, root
            ),
            "ga_vs_best_fixed": ga,
        }
    return out


def _ga_vs_best_fixed(
    cell: str, task: str, train_action: str, root: Path | None = None
) -> dict:
    base = Path(root) if root is not None else ROOT
    path = base / "results" / "v4_1" / "final" / f"ga5_{cell}.json"
    if not path.exists():
        return {"available": False, "reason": f"missing {path}"}
    report = json.loads(path.read_text(encoding="utf-8"))
    seeds = report.get("per_seed", {})
    if not seeds:
        return {"available": False, "reason": f"no per_seed in {path}"}
    out = {
        "available": True,
        "path": str(path),
        "train_selected_action": train_action,
        "per_seed": {},
    }
    missing = []
    for seed, seed_data in seeds.items():
        genome = seed_data.get("ga", {}).get("best")
        if not genome:
            missing.append(seed)
            continue
        g = CascadeGenome(
            lo=float(genome["lo"]),
            hi=float(genome["hi"]),
            use_second=int(genome["use_second"]),
        )
        per_split = {}
        for split in ("train", "dev", "confirm"):
            rows = load_rows(cell, split, root=root)
            ga = genome_metrics(g, rows)
            fixed = fixed_action_metrics(rows, train_action, task, calls=1.0)
            per_split[split] = {
                "ga": ga,
                "best_fixed_single": fixed,
                "ga_minus_best_fixed": {
                    "accuracy": round(ga["accuracy"] - fixed["accuracy"], 4),
                    "macro_f1": round(ga["macro_f1"] - fixed["macro_f1"], 4),
                    "scalar": round(ga["scalar"] - fixed["scalar"], 4),
                },
            }
        out["per_seed"][seed] = {
            "genome": {
                "lo": g.lo,
                "hi": g.hi,
                "use_second": int(g.use_second),
            },
            "splits": per_split,
        }
    if missing:
        return {"available": False, "reason": f"missing GA genomes for seeds {missing}", "path": str(path)}
    for split in ("dev", "confirm"):
        for tag, seed_filter in (("", None), ("3seed_", {"17", "23", "41"})):
            seed_data = [
                v for k, v in out["per_seed"].items()
                if seed_filter is None or k in seed_filter
            ]
            deltas_mf = [
                d["splits"][split]["ga_minus_best_fixed"]["macro_f1"]
                for d in seed_data
            ]
            deltas_j = [
                d["splits"][split]["ga_minus_best_fixed"]["scalar"]
                for d in seed_data
            ]
            out[f"summary_{tag}{split}"] = {
                "n_seeds": len(deltas_mf),
                "headline_metric": "scalar",
                "n_positive_seeds_macro_f1": sum(1 for d in deltas_mf if d > 0),
                "n_negative_seeds_macro_f1": sum(1 for d in deltas_mf if d < 0),
                "n_zero_seeds_macro_f1": sum(1 for d in deltas_mf if d == 0),
                "n_positive_seeds_scalar": sum(1 for d in deltas_j if d > 0),
                "n_negative_seeds_scalar": sum(1 for d in deltas_j if d < 0),
                "n_zero_seeds_scalar": sum(1 for d in deltas_j if d == 0),
                # Multiplicity-blind "any seed positive" flags, not tests.
                "any_seed_positive_macro_f1": any(d > 0 for d in deltas_mf),
                "any_seed_positive_scalar": any(d > 0 for d in deltas_j),
                "max_delta_macro_f1": max(deltas_mf) if deltas_mf else None,
                "min_delta_macro_f1": min(deltas_mf) if deltas_mf else None,
                "max_delta_scalar": max(deltas_j) if deltas_j else None,
                "min_delta_scalar": min(deltas_j) if deltas_j else None,
            }
    out["seeds_primary"] = ["17", "23", "41"]
    out["seeds_extension"] = ["59", "73"]
    return out


def grid_report(cells: Sequence[str], root: Path | None = None) -> dict:
    out = {}
    for cell in cells:
        task = CELL_SPECS[cell]["task"]
        rows_by_split = {split: load_rows(cell, split, root=root) for split in ("train", "dev", "confirm")}
        checks = {split: assert_labels(rows, task) for split, rows in rows_by_split.items()}
        train_rows = rows_by_split["train"]
        candidates = [genome_metrics(g, train_rows) for g in grid_genomes()]
        selected = select_best(candidates)
        diag = selection_diagnostics(candidates, selected)
        unique_switch_sets = len({
            _switch_mask(_genome_from_record(c), train_rows) for c in candidates
        })
        dev = genome_metrics(_genome_from_record(selected), rows_by_split["dev"])
        confirm = genome_metrics(_genome_from_record(selected), rows_by_split["confirm"])
        train_action = best_fixed_single(train_rows, task)["best_action"]
        out[cell] = {
            "task": task,
            "grid_values": list(GRID_VALUES),
            "n_candidates": len(candidates),
            "n_unique_switch_sets": unique_switch_sets,
            "claim_scope": "band genome family (use_second=1), threshold on noul_p only + never-switch",
            "budget_matched": True,
            "selected_on": "search_train",
            "splits": {split: SPLIT_NAMES[split] for split in SPLIT_NAMES},
            "label_checks": checks,
            "selected_train": selected,
            **diag,
            "eval_dev": dev,
            "eval_confirm": confirm,
            "train_selected_best_fixed_action": train_action,
            "train_selected_best_fixed_metrics": _train_selected_fixed(
                cell, task, train_action, root
            ),
            "fixed_baselines": {
                split: _descriptive_fixed(rows_by_split[split], task)
                for split in ("dev", "confirm")
            },
            "all_train": candidates,
        }
    return out


def _genome_from_record(record: dict) -> CascadeGenome:
    g = record["genome"]
    return CascadeGenome(lo=float(g["lo"]), hi=float(g["hi"]), use_second=int(g["use_second"]))


def exhaustive_report(cells: Sequence[str], top_k: int = 10, root: Path | None = None) -> dict:
    out = {}
    for cell in cells:
        task = CELL_SPECS[cell]["task"]
        rows_by_split = {split: load_rows(cell, split, root=root) for split in ("train", "dev", "confirm")}
        checks = {split: assert_labels(rows, task) for split, rows in rows_by_split.items()}
        train_rows = rows_by_split["train"]
        space = band_space_summary(train_rows)
        genomes = exhaustive_band_genomes(train_rows)
        if len(genomes) != space["n_candidates"]:
            raise ValueError(f"{cell}: candidate count {len(genomes)} != {space['n_candidates']}")
        candidates = [genome_metrics(g, train_rows) for g in genomes]
        selected = select_best(candidates)
        diag = selection_diagnostics(candidates, selected)
        unique_switch_sets = len({
            _switch_mask(_genome_from_record(c), train_rows) for c in candidates
        })
        ranked = sorted(candidates, key=_best_key, reverse=True)
        dev = genome_metrics(_genome_from_record(selected), rows_by_split["dev"])
        confirm = genome_metrics(_genome_from_record(selected), rows_by_split["confirm"])
        train_action = best_fixed_single(train_rows, task)["best_action"]
        out[cell] = {
            "task": task,
            **space,
            "n_unique_switch_sets": unique_switch_sets,
            "claim_scope": "band genome family (use_second=1), threshold on noul_p only + never-switch",
            "budget_matched": False,
            "selected_on": "search_train",
            "splits": {split: SPLIT_NAMES[split] for split in SPLIT_NAMES},
            "label_checks": checks,
            "selected_train": selected,
            **diag,
            "eval_dev": dev,
            "eval_confirm": confirm,
            "train_selected_best_fixed_action": train_action,
            "train_selected_best_fixed_metrics": _train_selected_fixed(
                cell, task, train_action, root
            ),
            "fixed_baselines": {
                split: _descriptive_fixed(rows_by_split[split], task)
                for split in ("dev", "confirm")
            },
            "top_train": ranked[:top_k],
        }
    return out
