import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_a5b_sensitivity as A  # noqa: E402


def test_signflip_three_of_sixteen_groups_is_0125():
    rows = []
    for i in range(16):
        rows.append({
            "group_id": f"g{i}",
            "switch_correct": True,
            "noul_p": 0.0,
            "gold": True,
        })
    mask_a = np.zeros(16, bool)
    mask_b = np.zeros(16, bool)
    mask_b[:3] = True
    out = A.signflip_p(rows, mask_a, mask_b)
    assert out["method"] == "exact"
    assert out["n_nonzero_groups"] == 3
    assert abs(out["p_one_sided"] - 0.125) < 1e-12


def test_signflip_no_nonzero_groups_is_one():
    rows = [{"group_id": f"g{i}", "switch_correct": False, "noul_p": 0.9, "gold": False} for i in range(4)]
    out = A.signflip_p(rows, np.zeros(4, bool), np.zeros(4, bool))
    assert out["p_one_sided"] == 1.0


def test_dual_scores_not_identifiable_below_five_positives():
    X = np.zeros((10, 3))
    y = np.array([1, 1, 1, 1, 0, 0, 0, -1, -1, -1])
    groups = np.arange(10)
    oof, full, meta = A.dual_scores(X, y, groups, [X, X])
    assert oof is None and full is None
    assert meta["status"] == "not_identifiable"
