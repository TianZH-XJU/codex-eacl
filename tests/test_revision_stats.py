import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_revision_stats as R  # noqa: E402
from evolution import CascadeGenome  # noqa: E402


def pairs(corrects, calls=None, golds=None):
    if calls is None:
        calls = [1] * len(corrects)
    if golds is None:
        golds = [True] * len(corrects)
    return [
        (f"g{i}", int(c), f"k{i}", bool(g), int(n))
        for i, (c, g, n) in enumerate(zip(corrects, golds, calls))
    ]


def test_macro_f1_and_j_score():
    p = pairs([True, True], calls=[1, 1], golds=[True, False])
    assert R.macro_f1(p) == 1.0
    q = pairs([True, True], calls=[2, 2], golds=[True, False])
    assert R.j_score(q) == 0.95


def test_paired_test_identical():
    a = pairs([True, False, True, False])
    b = pairs([True, False, True, False])
    got = R.paired_test(a, b, n_boot=100)
    assert got["identical_predictions"] is True
    assert got["macro_f1"]["est"] == 0.0
    assert got["macro_f1"]["ci95"] == [0.0, 0.0]
    assert got["macro_f1"]["p_value"] == 1.0


def test_paired_test_better_policy():
    a = pairs([False] * 20)
    b = pairs([True] * 20)
    got = R.paired_test(a, b, n_boot=200)
    assert got["identical_predictions"] is False
    assert got["macro_f1"]["est"] > 0
    assert got["macro_f1"]["excludes_zero"] is True
    assert got["j"]["est"] > 0


def test_holm_known_values_and_edges():
    assert R.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert R.holm([0.5, 0.9]) == [1.0, 1.0]
    assert R.holm([]) == []
    assert R.holm([0.001]) == [0.001]
    assert R.holm([0.02, 0.02]) == [0.04, 0.04]


def test_degenerate_cost_only_is_not_inferential():
    # Same correctness, different calls: macro-F1 delta is zero, J delta is pure cost.
    a = pairs([True, False], calls=[1, 1], golds=[True, False])
    b = pairs([True, False], calls=[2, 2], golds=[True, False])
    got = R.paired_test(a, b, n_boot=100)
    assert got["cost_only"] is True
    assert got["identical_correctness"] is True
    assert got["identical_calls"] is False
    assert got["macro_f1"]["degenerate"] is True
    assert got["j"]["est"] == -0.05
    assert got["j"]["degenerate"] is True
    assert got["j"]["inferential"] is False
    assert got["j"]["p_value"] >= 2 / 101


def test_negative_direction_and_guards():
    a = pairs([True] * 20)
    b = pairs([False] * 20)
    got = R.paired_test(a, b, n_boot=100)
    assert got["macro_f1"]["est"] < 0
    assert got["macro_f1"]["ci95"][1] < 0
    with pytest.raises(ValueError):
        R.paired_test(a, b[:-1], n_boot=10)
    with pytest.raises(ValueError):
        R.paired_test(a, [(p[0], p[1], "other", p[3], p[4]) for p in b], n_boot=10)
    with pytest.raises(ValueError):
        R.paired_test(a, [(p[0], p[1], p[2], False, p[4]) for p in b], n_boot=10)


def test_multirow_group_bootstrap():
    a = [
        ("g1", 1, "a1", True, 1), ("g1", 0, "a2", False, 1),
        ("g2", 1, "b1", True, 1), ("g2", 1, "b2", True, 1),
    ]
    b = [
        ("g1", 1, "a1", True, 1), ("g1", 1, "a2", False, 1),
        ("g2", 1, "b1", True, 1), ("g2", 0, "b2", True, 1),
    ]
    got = R.paired_test(a, b, n_boot=50)
    assert got["n_groups"] == 2
    assert got["n"] == 4


def test_paired_utility_test_sign_and_degenerate():
    rows = [
        {"key": "a", "gold": True, "group_id": "g1", "noul_p": 0.9,
         "switch_choice": "vulnerable", "switch_correct": True},
        {"key": "b", "gold": False, "group_id": "g2", "noul_p": 0.9,
         "switch_choice": "secure", "switch_correct": True},
        {"key": "c", "gold": True, "group_id": "g3", "noul_p": 0.1,
         "switch_choice": "vulnerable", "switch_correct": True},
        {"key": "d", "gold": False, "group_id": "g4", "noul_p": 0.1,
         "switch_choice": "secure", "switch_correct": True},
    ]
    never = [False] * 4
    always = [True] * 4
    got = R.paired_utility_test(rows, never, always, "code", n_boot=100)
    assert got["est_pp"] > 0
    assert got["switches_a"] == 0 and got["switches_b"] == 4
    same = R.paired_utility_test(rows, never, never, "code", n_boot=50)
    assert same["est_pp"] == 0.0
    assert same["degenerate"] is True

    # Same net delta (+1), different switch counts -> pure cost difference.
    one = [False, True, False, False]
    two = [False, True, False, True]
    cost = R.paired_utility_test(rows, one, two, "code", n_boot=50)
    assert cost["same_net_delta"] is True
    assert cost["cost_only"] is True
    assert cost["inferential"] is False


def test_policy_fixed_and_pair_rows():
    rows = [
        {"key": "a", "gold": True, "group_id": "g1", "noul_p": 0.9,
         "switch_choice": "vulnerable", "switch_correct": True},
        {"key": "b", "gold": False, "group_id": "g2", "noul_p": 0.9,
         "switch_choice": "secure", "switch_correct": True},
    ]
    noul = R.pair_rows(rows, R.policy_fixed("noul", "code"))
    choice = R.pair_rows(rows, R.policy_fixed("choice", "code"))
    assert [p[1] for p in noul] == [1, 0]
    assert [p[1] for p in choice] == [1, 1]
    assert all(p[4] == 1 for p in noul + choice)
    g = CascadeGenome(0.0, 1.0, 1)
    switched = R.pair_rows(rows, R.policy_genome(g))
    assert [p[4] for p in switched] == [2, 2]
