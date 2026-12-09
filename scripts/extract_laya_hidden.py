#!/usr/bin/env python3
"""A5-B: extract frozen Laya input representations for signed utility.

Exact cached first-call input: state ``{"message": text}`` and the single NOUL
question (id ``q``), matching ``build_policy_cache.py``.  We run the encoder on
that assembled batch and pool the first token and the state span from the last
layer and a fixed mid layer (15/28).  No NOUL/CHOICE answer is read.

Laya's documented adapter exposes no hidden-state API, but its loaded Agent
exposes ``self.model``; this script deliberately uses only the encoder forward.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_utility_text_features import ADAPTERS, join_text, load_text_rows  # noqa: E402
from evolution.revision import CELL_SPECS, cache_path, load_rows  # noqa: E402
from laya.common import collate_items  # noqa: E402
from models.laya_adapter import LayaAdapter  # noqa: E402

SPLITS = ("train", "dev", "confirm")


def git_sha():
    import subprocess

    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except Exception:
        return None


def pool_split(agent, texts: list[str], task: str) -> dict:
    q = ADAPTERS[task].build_question({"text": ""})["noul"]
    internal = {"q": agent._to_internal(dict(q))}
    model = agent.model
    model.eval()
    hidden = model.encoder.config.hidden_size
    n_layers = model.encoder.config.num_hidden_layers
    mid_layer = min(15, n_layers - 1)
    first_last = np.zeros((len(texts), hidden), dtype=np.float32)
    mean_last = np.zeros_like(first_last)
    first_mid = np.zeros_like(first_last)
    mean_mid = np.zeros_like(first_last)
    n_tokens = np.zeros(len(texts), dtype=np.int32)
    truncated = np.zeros(len(texts), dtype=bool)
    n_trunc = 0
    rss = psutil.Process().memory_info().rss
    t0 = time.perf_counter()
    forwards = 0
    for i, text in enumerate(texts):
        items = agent._encode_state({"message": text}, ["q"], internal)
        b = collate_items([items], agent.tok.pad_token_id)
        n = int(b["attention_mask"][0].sum())
        used = int(items[0]["state_stats"]["state_tokens_used"])
        start = max(0, n - used - 1)
        with torch.no_grad():
            out = model.encoder(
                input_ids=b["input_ids"],
                attention_mask=b["attention_mask"],
                output_hidden_states=True,
            )
        forwards += 1
        rss = max(rss, psutil.Process().memory_info().rss)
        hs = out.hidden_states
        last = hs[-1][0, :n]
        mid = hs[mid_layer][0, :n]
        first_last[i] = last[0].cpu().numpy()
        mean_last[i] = last[start:n - 1].mean(0).cpu().numpy()
        first_mid[i] = mid[0].cpu().numpy()
        mean_mid[i] = mid[start:n - 1].mean(0).cpu().numpy()
        n_tokens[i] = n
        truncated[i] = bool(items[0]["state_stats"].get("truncated"))
        n_trunc += int(truncated[i])
    return {
        "first_last": first_last,
        "mean_last": mean_last,
        "first_mid": first_mid,
        "mean_mid": mean_mid,
        "n_tokens": n_tokens,
        "valid": np.ones(len(texts), dtype=bool),
        "truncated": truncated,
        "n_truncated": n_trunc,
        "seconds": round(time.perf_counter() - t0, 2),
        "forwards": forwards,
        "peak_rss_mb": round(rss / 2**20, 1),
        "hidden": hidden,
        "layers": n_layers,
        "mid_layer": mid_layer,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="code_laya,findver_laya")
    ap.add_argument("--max-per-split", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    cells = [c.strip() for c in args.cells.split(",") if c.strip()]
    unknown = [c for c in cells if c not in CELL_SPECS]
    if unknown:
        raise SystemExit(f"unknown cells: {unknown}")
    out_dir = Path(args.out_dir) if args.out_dir else (
        ROOT / "results" / "v4_1" / "revision" / "smoke" / "features"
        if args.smoke
        else ROOT / "results" / "v4_1" / "features"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter = LayaAdapter().load(device="cpu")
    agent = adapter._agent
    import transformers

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repo_commit": git_sha(),
        "model": "laya",
        "revision": adapter.revision,
        "source_revision": "b9fe351",
        "laya_pkg": getattr(adapter, "_pkg_version", None),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cpu",
        "dtype": "float32",
        "threads": 2,
        "max_len": agent.cfg.get("max_len"),
        "head_max_len": agent.cfg.get("head_max_len"),
        "hidden_size": int(agent.model.encoder.config.hidden_size),
        "num_layers": int(agent.model.encoder.config.num_hidden_layers),
        "mid_layer": min(15, int(agent.model.encoder.config.num_hidden_layers) - 1),
        "mid_layer_note": "fixed before the run; no layer search",
        "pooling": ["first_last", "mean_last", "first_mid", "mean_mid"],
        "mean_pool_span": "state/context tokens only",
        "first_token_note": "position 0 is the encoder CLS token",
        "input_request": {"state": "{'message': text}", "questions": {"q": "NOUL question only"}},
        "feature_source": "input-only encoder forward; no NOUL/CHOICE answer is read",
        "cells": {},
    }
    for cell in cells:
        spec = CELL_SPECS[cell]
        task = spec["task"]
        manifest["cells"][cell] = {}
        for split in SPLITS:
            rows = load_rows(cell, split)
            if args.max_per_split:
                rows = rows[: args.max_per_split]
            adapter_check = ADAPTERS[task]
            if adapter_check.build_question(rows[0])["noul"] != adapter_check.build_question({"text": ""})["noul"]:
                raise ValueError(f"{cell}/{split}: NOUL question depends on the row; assembly assumption broken")
            texts = join_text(rows, load_text_rows(task, split))
            feats = pool_split(agent, texts, task)
            payload = {
                "first_last": feats["first_last"],
                "mean_last": feats["mean_last"],
                "first_mid": feats["first_mid"],
                "mean_mid": feats["mean_mid"],
                "n_tokens": feats["n_tokens"],
                "valid": feats["valid"],
                "truncated": feats["truncated"],
                "hidden": np.asarray(feats["hidden"], dtype=np.int32),
                "keys": np.asarray([r["key"] for r in rows], dtype=object),
                "groups": np.asarray([r["group_id"] for r in rows], dtype=object),
                "gold": np.asarray([bool(r["gold"]) for r in rows], dtype=bool),
                "noul_p": np.asarray([float(r["noul_p"]) for r in rows], dtype=np.float64),
                "switch_correct": np.asarray([bool(r["switch_correct"]) for r in rows], dtype=bool),
            }
            path = out_dir / f"laya_hidden_{cell}_{split}.npz"
            np.savez_compressed(path, **payload)
            manifest["cells"][cell][split] = {
                "n": len(rows),
                "n_truncated": feats["n_truncated"],
                "n_groups": len({r["group_id"] for r in rows}),
                "tokens_total": int(feats["n_tokens"].sum()),
                "tokens_max": int(feats["n_tokens"].max()) if len(rows) else 0,
                "seconds": feats["seconds"],
                "forwards": feats["forwards"],
                "peak_rss_mb": feats["peak_rss_mb"],
                "hidden_size": feats["hidden"],
                "num_layers": feats["layers"],
                "file": path.relative_to(ROOT).as_posix(),
                "cache": cache_path(cell, split).relative_to(ROOT).as_posix(),
            }
            print(f"{cell}/{split}: n={len(rows)} truncated={feats['n_truncated']} "
                  f"seconds={feats['seconds']} peak_rss_mb={feats['peak_rss_mb']} -> {path.name}")
    manifest_path = out_dir / "laya_hidden_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
