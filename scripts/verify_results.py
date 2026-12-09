"""Verify the committed headline results against the JSON artifacts.

Usage:
    python scripts/verify_results.py
    python scripts/verify_results.py --json

Exit code 0 means every checked value matches the artifact used by the paper.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "v4_1" / "final"
CACHE = {}


def load(name: str):
    if name not in CACHE:
        CACHE[name] = json.loads((FINAL / name).read_text(encoding="utf-8"))
    return CACHE[name]


def check(name, got, expected, note=""):
    ok = got == expected
    return {"check": name, "got": got, "expected": expected, "ok": ok, "note": note}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args()

    checks = []
    stats = load("revision_stats.json")
    checks.append(check("records", stats["n_comparisons"], 132))
    inferential = sum(1 for c in stats["comparisons"] if c.get("macro_f1", {}).get("inferential"))
    checks.append(check("macro_f1_inferential_tests", inferential, 31))

    ga = [c for c in stats["comparisons"] if c.get("family") == "a1_ga"]
    checks.append(check("ga_comparisons", len(ga), 40))
    checks.append(check("ga_intervals_excluding_zero", sum(1 for c in ga if c["macro_f1"]["excludes_zero"]), 0))

    band = load("exhaustive_band.json")["data"]
    checks.append(check("exact_candidates_per_cell", sorted({v["n_candidates"] for v in band.values()}), [1831]))

    inc = load("feature_incremental.json")["data"]["findver_laya"]["incremental_signal"]["by_arm_model"]
    lsa = inc["B2_minus_B0_logreg3"]
    checks.append(check("lsa_increment_pp", lsa["est_pp"], 6.48))
    checks.append(check("lsa_ci95_pp", lsa["ci95_pp"], [0.09, 12.89]))

    sens = load("a5b_sensitivity.json")
    refit = sens["b3_subset"]["code_laya"]["incremental"]["B3_minus_B0_logreg3"]
    checks.append(check("hidden_refit_pp", refit["est_pp"], 6.88))
    checks.append(check("hidden_refit_exact_p", round(refit["exact_signflip"]["p_one_sided"], 2), 0.34))

    accepted = []
    for cell, payload in sens["b5"].items():
        inc = payload.get("incremental", {}).get("B0+B2_minus_B0")
        if inc is not None:
            accepted.append(bool(inc.get("acceptance")))
    checks.append(check("dual_head_accepted_cells", sum(accepted), 0, "0 of 3 identifiable cells"))

    cal = load("calibration.json")["cells"]
    improved = sum(
        1
        for v in cal.values()
        if v["temp_scaled"]["confirm"]["ece15"] < v["raw"]["confirm"]["ece15"]
    )
    checks.append(check("ece_improved_cells", improved, 3))

    pb = load("processbench_selective.json")["cells"]
    checks.append(check("aurc_laya", round(pb["math_laya"]["aurc_confirm"], 3), 0.894))
    checks.append(check("aurc_vela", round(pb["math_vela"]["aurc_confirm"], 3), 0.883))

    if args.json:
        print(json.dumps(checks, indent=2))
    else:
        width = max(len(c["check"]) for c in checks)
        for c in checks:
            status = "PASS" if c["ok"] else "FAIL"
            print(f"{status}  {c['check']:<{width}}  got={c['got']!r} expected={c['expected']!r}")
        print()
        print(f"{sum(c['ok'] for c in checks)}/{len(checks)} checks passed")
    return 0 if all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
