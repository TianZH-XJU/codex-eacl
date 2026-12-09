import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_feature_incremental as F  # noqa: E402


def test_code_extra_finite():
    x = F.code_extra("int f(int x){ if (x) { return 1; } return 0; }")
    assert len(x) == 7
    assert np.all(np.isfinite(x))


def test_findver_extra_overlap():
    text = "Claim: A is true.\n\nEvidence:\nA is true and 3 reports agree."
    x = F.findver_extra(text)
    assert len(x) == 5
    assert np.all(np.isfinite(x))
    assert x[0] > 0  # lexical overlap


def test_build_features_shapes():
    code = F.build_features("code", ["int f(){return 0;}", "void g(){}"])
    find = F.build_features("findver", ["Claim: a\n\nEvidence:\nb", "Claim: c\n\nEvidence:\nd"])
    assert code.shape == (2, 12)
    assert find.shape == (2, 10)


def test_spline_block_fit_on_train_only():
    train_p = np.linspace(0.05, 0.95, 20)
    z = F.spline_block(train_p, train_p) if hasattr(F, "spline_block") else F.spline_fit(train_p).transform(train_p.reshape(-1, 1))
    assert z.shape[0] == 20
    assert z.shape[1] > 1
    assert np.all(np.isfinite(z))


def test_fold_local_scores_shapes():
    rows = [
        {"noul_p": 0.1 + 0.8 * (i / 29), "group_id": f"g{i}"}
        for i in range(30)
    ]
    y = np.array([1 if i % 3 == 0 else (-1 if i % 3 == 1 else 0) for i in range(30)])
    groups = np.array([r["group_id"] for r in rows])
    s = F.fold_local_scores(rows, None, None, "B0", "code", y, groups, "ridge")
    assert s.shape == (30,)
    assert np.all(np.isfinite(s))


def test_load_hidden_rejects_key_mismatch(tmp_path):
    rows = [
        {"key": "a", "group_id": "g1", "gold": True, "noul_p": 0.2, "switch_correct": True},
        {"key": "b", "group_id": "g2", "gold": False, "noul_p": 0.7, "switch_correct": False},
    ]
    p = tmp_path / "vela_hidden_code_vela_train.npz"
    np.savez_compressed(
        p,
        first_last=np.zeros((2, 3)), mean_last=np.zeros((2, 3)),
        first_mid=np.zeros((2, 3)), mean_mid=np.zeros((2, 3)),
        n_tokens=np.array([3, 3]), valid=np.array([True, True]),
        keys=np.array(["b", "a"], dtype=object), groups=np.array(["g2", "g1"], dtype=object),
        gold=np.array([False, True]), noul_p=np.array([0.7, 0.2]),
        switch_correct=np.array([False, True]),
    )
    X, err, valid = F.load_hidden(tmp_path, "code_vela", "train", rows, "vela")
    assert X is None and valid is None
    assert "key order mismatch" in err


def test_policy_macro_f1_is_bounded():
    rows = [
        {"gold": True, "switch_choice": "vulnerable"},
        {"gold": False, "switch_choice": "secure"},
    ]
    mask = np.array([True, False])
    # non-switch second row is correct only if noul was correct; synthetic noul key is absent
    f = F.policy_macro_f1([{"gold": True, "switch_choice": "vulnerable", "noul_p": 0.9},
                           {"gold": False, "switch_choice": "secure", "noul_p": 0.1}], mask, "code")
    assert 0.0 <= f <= 1.0

