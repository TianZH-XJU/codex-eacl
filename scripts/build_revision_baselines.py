#!/usr/bin/env python3
"""A1-A3 revision baselines: CHOICE-only, 22-point grid, exhaustive band.

All analyses replay committed caches; no model calls are made.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evolution.revision import (  # noqa: E402
    CELL_SPECS,
    SPLIT_NAMES,
    cache_path,
    choice_only_report,
    exhaustive_report,
    grid_report,
)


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


def write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--cells", default="all", help="all or comma-separated cell ids")
    ap.add_argument("--only", default="all", choices=["a1", "a2", "a3", "all"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cells = list(CELL_SPECS) if args.cells == "all" else [c.strip() for c in args.cells.split(",") if c.strip()]
    if not cells:
        raise SystemExit("no cells selected")
    unknown = [c for c in cells if c not in CELL_SPECS]
    if unknown:
        raise SystemExit(f"unknown cells: {unknown}")

    out_dir = Path(args.out_dir) if args.out_dir else (
        ROOT / "results" / "v4_1" / "revision" / "smoke"
        if args.smoke
        else ROOT / "results" / "v4_1" / "final"
    )
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    inputs = {
        cell: {
            split: str(cache_path(cell, split).relative_to(ROOT))
            for split in SPLIT_NAMES
        }
        for cell in cells
    }
    base = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repo_commit": git_sha(),
        "protocol": "v4.1-revision-v2",
        "metric": "macro_f1",
        "lam": 0.05,
        "seeds": [17, 23, 41, 59, 73],
        "model_calls": 0,
        "smoke": bool(args.smoke),
        "cells": cells,
        "inputs": inputs,
        "status": "passed",
    }

    if args.only in ("a1", "all"):
        report = dict(base)
        report["experiment"] = "A1 choice-only baseline"
        report["data"] = choice_only_report(cells)
        write(out_dir / "choice_only_baseline.json", report)

    if args.only in ("a2", "all"):
        report = dict(base)
        report["experiment"] = "A2 22-point deterministic grid"
        report["data"] = grid_report(cells)
        write(out_dir / "grid_22.json", report)

    if args.only in ("a3", "all"):
        report = dict(base)
        report["experiment"] = "A3 exhaustive band enumeration"
        report["data"] = exhaustive_report(cells)
        write(out_dir / "exhaustive_band.json", report)


if __name__ == "__main__":
    main()
