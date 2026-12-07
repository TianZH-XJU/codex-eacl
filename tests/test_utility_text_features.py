import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_utility_text_features as A  # noqa: E402


def trow(key, text, gold=True, group="g1"):
    return {"key": key, "text": text, "gold": gold, "group_id": group}


def crow(key, gold=True, group="g1"):
    return {
        "key": key,
        "gold": gold,
        "group_id": group,
        "noul_p": 0.9 if gold else 0.1,
        "switch_choice": "vulnerable" if gold else "secure",
        "switch_correct": True,
    }


def test_code_features_are_length_only():
    text = "int f() {\n  return 1;\n}\n"
    got = A.code_features(text)
    assert got == [len(text), 6, 3, 3, len("  return 1;")]


def test_findver_features_claim_evidence_ratio():
    text = "Claim: A is true.\n\nEvidence:\nA is true. B is false."
    got = A.findver_features(text)
    assert got[0] == len("A is true.")
    assert got[1] == len("A is true. B is false.")
    assert got[2] == 6
    assert got[3] == 3
    assert abs(got[4] - len("A is true.") / (len("A is true. B is false.") + 1)) < 1e-9


def test_join_text_by_key_and_checks_metadata():
    cache = [crow("k1"), crow("k2", gold=False)]
    text = [trow("k2", "two", gold=False), trow("k1", "one", gold=True)]
    assert A.join_text(cache, text) == ["one", "two"]
    with pytest.raises(ValueError):
        A.join_text(cache, [trow("k1", "one", gold=False)])
    with pytest.raises(ValueError):
        A.join_text(cache, [trow("k1", "one", group="other")])
    with pytest.raises(ValueError):
        A.join_text(cache, [trow("k1", "one"), trow("k1", "dup")])
    with pytest.raises(ValueError):
        A.join_text(cache, [trow("k1", "one")])  # k2 missing


def test_text_features_ignore_labels_and_metadata():
    text = "int f() {\n  return 1;\n}\n"
    base = A.build_x([crow("k1")], [text], "code")
    changed = crow("k1")
    changed.update({"gold": False, "switch_choice": "secure", "switch_correct": False, "group_id": "other"})
    assert np.array_equal(base, A.build_x([changed], [text], "code"))


def test_empty_text_and_missing_evidence_are_finite():
    assert A.code_features("") == [0.0, 0.0, 0.0, 0.0, 0.0]
    got = A.findver_features("Claim: A is true.\n")
    assert all(np.isfinite(got))
    assert got[1] == 0.0
    assert got[4] == float(len("A is true."))


def test_build_x_shape_and_threshold_json():
    cache = [crow("k1"), crow("k2")]
    text = ["a b", "c d e"]
    X = A.build_x(cache, text, "code")
    assert X.shape == (2, 5)
    assert A.threshold_for_json(float("inf")) == (None, True)
    assert A.threshold_for_json(0.1234567) == (0.123457, False)


def test_delta_uses_choice_and_noul_correctness():
    rows = [
        crow("k1", gold=True),                 # choice correct, noul correct -> 0
        crow("k2", gold=False),                # choice correct, noul correct -> 0
    ]
    rows[0]["switch_correct"] = False          # choice wrong, noul correct -> -1
    rows[0]["switch_choice"] = "secure"
    rows[1]["noul_p"] = 0.9                    # noul wrong, choice correct -> +1
    got = A.delta(rows, "code")
    assert got.tolist() == [-1, 1]


def test_fit_full_single_class_is_constant_mean():
    X = np.asarray([[1.0], [2.0], [3.0]])
    zeros = np.zeros(3, dtype=int)
    ones = np.ones(3, dtype=int)
    assert A.fit_full(X, zeros, "logreg3")(X).tolist() == [0.0, 0.0, 0.0]
    assert A.fit_full(X, ones, "ridge")(X).tolist() == [1.0, 1.0, 1.0]


def test_paired_net_bootstrap_sign_and_identical_masks():
    rows = [
        {"key": "a", "gold": True, "group_id": "g1", "noul_p": 0.9, "switch_choice": "vulnerable", "switch_correct": True},
        {"key": "b", "gold": False, "group_id": "g2", "noul_p": 0.9, "switch_choice": "secure", "switch_correct": True},
        {"key": "c", "gold": True, "group_id": "g3", "noul_p": 0.1, "switch_choice": "vulnerable", "switch_correct": True},
        {"key": "d", "gold": False, "group_id": "g4", "noul_p": 0.1, "switch_choice": "secure", "switch_correct": True},
    ]
    never = [False] * 4
    always = [True] * 4
    got = A.paired_net_bootstrap(rows, never, always, n_boot=100, seed=17)
    assert got["est_pp"] > 0
    assert got["n_boot"] == 100 and got["seed"] == 17
    same = A.paired_net_bootstrap(rows, never, never, n_boot=50, seed=17)
    assert same["est_pp"] == 0.0
    assert same["ci95_pp"] == [0.0, 0.0]
    with pytest.raises(ValueError):
        A.paired_net_bootstrap(rows, never, always[:-1], n_boot=10)
