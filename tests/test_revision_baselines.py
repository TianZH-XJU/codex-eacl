import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evolution import CascadeGenome, evaluate  # noqa: E402
from evolution.revision import (  # noqa: E402
    band_space_summary,
    best_fixed_single,
    choice_correct,
    choice_label,
    exhaustive_band_genomes,
    genome_metrics,
    grid_genomes,
    label_check,
    metrics_from_correct,
    noul_correct,
    select_best,
    selection_diagnostics,
)


def row(gold, p, choice, switch_ok=True, key="k"):
    return {
        "key": key,
        "gold": gold,
        "noul_p": p,
        "switch_choice": choice,
        "switch_correct": switch_ok,
        "group_id": "g1",
    }


def rec(lo, hi, use, scalar=0.5, mf=0.5, acc=0.5, calls=1.0, switches=0.0):
    return {
        "scalar": scalar,
        "macro_f1": mf,
        "accuracy": acc,
        "calls_per_row": calls,
        "switches_per_row": switches,
        "genome": {"lo": lo, "hi": hi, "use_second": use},
        "never_switch": use == 0,
        "width": hi - lo,
    }


def test_choice_label_mapping_and_label_check():
    code_ok = row(True, 0.9, "vulnerable", True, "a")
    code_wrong = row(True, 0.9, "secure", False, "b")
    mismatch = row(True, 0.9, "vulnerable", False, "c")
    find_ok = row(False, 0.1, "not_supported", True, "d")
    unknown = row(False, 0.5, "maybe", True, "e")
    missing = row(False, 0.5, "secure", None, "f")
    assert choice_label(code_ok, "code") == 1
    assert choice_correct(code_ok, "code") is True
    assert choice_correct(code_wrong, "code") is False
    assert choice_label(find_ok, "findver") == 0
    assert choice_correct(find_ok, "findver") is True
    check = label_check([code_ok, mismatch, unknown, missing], "code")
    assert check == {
        "n": 4,
        "unknown": 1,
        "mismatch": 1,
        "missing_switch_correct": 1,
    }


def test_metrics_from_correct_matches_fitness_no_switch():
    rows = [
        row(True, 0.9, "vulnerable", True, "a"),
        row(False, 0.2, "secure", True, "b"),
        row(True, 0.3, "secure", False, "c"),
        row(False, 0.8, "vulnerable", False, "d"),
    ]
    correct = [noul_correct(r) for r in rows]
    got = metrics_from_correct(rows, correct)
    fit = evaluate(CascadeGenome(lo=0.0, hi=0.0, use_second=0), rows, primary="macro_f1")
    assert got["accuracy"] == fit["accuracy"]
    assert got["macro_f1"] == fit["macro_f1"]
    assert got["balanced_accuracy"] == fit["balanced_accuracy"]


def test_metrics_do_not_crash_on_single_class_or_empty():
    with pytest.raises(ValueError):
        metrics_from_correct([], [])
    rows = [row(True, 0.9, "vulnerable", True, "a"), row(True, 0.8, "secure", False, "b")]
    got = metrics_from_correct(rows, [False, False])
    assert got["n_positive"] == 2
    assert got["accuracy"] == 0.0


def test_best_fixed_single_uses_macro_f1():
    rows = [
        row(True, 0.8, "vulnerable", True, "a"),
        row(False, 0.7, "secure", True, "b"),
        row(True, 0.3, "vulnerable", True, "c"),
        row(False, 0.2, "secure", True, "d"),
    ]
    best = best_fixed_single(rows, "code")
    assert best["best_action"] == "choice"
    assert best["choice"]["macro_f1"] >= best["noul"]["macro_f1"]
    assert best["noul"]["calls_per_row"] == 1.0
    assert best["choice"]["calls_per_row"] == 1.0


def test_best_fixed_single_tie_prefers_noul_and_records_policy():
    rows = [
        row(True, 0.8, "vulnerable", True, "a"),
        row(False, 0.2, "secure", True, "b"),
    ]
    best = best_fixed_single(rows, "code")
    assert best["tie"] is True
    assert best["best_action"] == "noul"
    assert "NOUL" in best["tie_policy"]


def test_grid_has_22_candidates_and_all_pairs_strict():
    genomes = grid_genomes()
    assert len(genomes) == 22
    bands = [g for g in genomes if g.use_second == 1]
    assert len(bands) == 21
    assert all(g.lo < g.hi for g in bands)
    assert {round(g.lo, 1) for g in bands} == {0.0, 0.2, 0.4, 0.5, 0.6, 0.8}
    vecs = {(g.lo, g.hi, g.use_second) for g in genomes}
    assert (0.0, 1.0, 1) in vecs
    assert (0.0, 0.0, 0) in vecs


def test_exhaustive_band_count_single_points_and_invalid_p():
    rows = [row(True, p, "vulnerable", True, f"k{i}") for i, p in enumerate((0.2, 0.5, 0.5, 0.8))]
    genomes = exhaustive_band_genomes(rows)
    assert len(genomes) == 3 * 4 // 2 + 1
    vecs = {(g.lo, g.hi, g.use_second) for g in genomes}
    assert (0.5, 0.5, 1) in vecs
    assert (0.2, 0.8, 1) in vecs
    assert (0.0, 0.0, 0) in vecs
    many = [row(True, i / 60.0, "vulnerable", True, f"m{i}") for i in range(60)]
    assert len(exhaustive_band_genomes(many)) == 60 * 61 // 2 + 1
    assert band_space_summary(many) == {
        "n_distinct_noul_p": 60,
        "n_intervals": 1830,
        "n_candidates": 1831,
    }

    dirty = [
        row(True, None, "vulnerable", True, "a"),
        row(True, float("nan"), "vulnerable", True, "b"),
        row(True, float("inf"), "vulnerable", True, "c"),
        row(True, -0.1, "vulnerable", True, "d"),
        row(True, 1.1, "vulnerable", True, "e"),
        row(True, 0.5, "vulnerable", True, "f"),
    ]
    assert band_space_summary(dirty)["n_distinct_noul_p"] == 1
    assert len(exhaustive_band_genomes(dirty)) == 2
    assert noul_correct(dirty[0]) is False


def test_select_best_prefers_never_switch_on_full_tie():
    never = rec(0.0, 0.0, 0)
    inert = rec(0.0, 0.2, 1)
    assert select_best([inert, never]) is never
    diag = selection_diagnostics([inert, never], never)
    assert diag["n_tied"] == 2
    assert diag["tied_genomes_sample"] == [inert["genome"], never["genome"]]


def test_select_best_prefers_fewer_calls_then_switches_then_width():
    two_calls = rec(0.2, 0.8, 1, calls=2.0, switches=1.0)
    one_call = rec(0.2, 0.8, 1, calls=1.0, switches=1.0)
    assert select_best([two_calls, one_call]) is one_call
    a = rec(0.2, 0.8, 1, switches=1.0)
    b = rec(0.2, 0.8, 1, switches=0.0)
    assert select_best([a, b]) is b
    wide = rec(0.1, 0.9, 1, switches=1.0)
    narrow = rec(0.2, 0.8, 1, switches=1.0)
    assert select_best([wide, narrow]) is narrow


def test_fixed_switch_uses_fail_closed_evaluate_semantics():
    rows = [
        row(True, None, "vulnerable", True, "a"),
        row(False, 0.9, "secure", True, "b"),
    ]
    got = genome_metrics(CascadeGenome(0.0, 1.0, 1), rows)
    assert got["n_missing"] == 1
    assert got["calls_per_row"] == 1.5
