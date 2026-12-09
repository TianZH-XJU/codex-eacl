#!/usr/bin/env python3
"""A5-B: extract frozen Vela input representations for signed utility.

Exact first-call input: state is the cache's ``{"message": text}`` dict and the
only question is the NOUL question (id ``q``), matching ``build_policy_cache.py``.
We forward that assembled input once and pool:
  * the first token (BOS; ModernBERT has no trained CLS) and the state span mean
    from the last layer;
  * the same two pools from a fixed mid layer (15/22).
No NOUL/CHOICE answer is read.  Rows whose assembled input would be truncated
are kept and flagged, because the cache call windows long inputs instead.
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
sys.path.insert(0, str(ROOT / "models" / "vela"))

from analyze_utility_text_features import ADAPTERS, join_text, load_text_rows  # noqa: E402
from evolution.revision import CELL_SPECS, cache_path, load_rows  # noqa: E402
from models.vela_adapter import VelaAdapter  # noqa: E402
from vela2_inference import system_one_to_predict  # noqa: E402

MID_LAYER = 15
SPLITS = ("train", "dev", "confirm")
TOKEN_BUDGET = 8192
MAX_BATCH = 2


def git_sha() -> str | None:
    import subprocess

    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except Exception:
        return None


def assemble(engine, text: str, noul_question: dict):
    req, _ = system_one_to_predict({"message": text}, {"q": dict(noul_question)})
    parts, generic, _ = engine._to_generic(req)
    rec = engine._assemble(engine._prep({"parts": parts, "questions": generic}))
    start, end, _ = rec["ranges"]["context"]
    return np.asarray(rec["ids"], dtype=np.int64), int(start), int(end), rec["trunc"]


def pool_split(engine, texts: list[str], task: str) -> dict:
    q = ADAPTERS[task].build_question({"text": ""})["noul"]
    ids_list, spans, truncated = [], [], []
    for text in texts:
        ids, start, end, trunc = assemble(engine, text, q)
        ids_list.append(ids)
        spans.append((start, end))
        truncated.append(bool(trunc.get("protected_cut", 0)))

    order = sorted(range(len(ids_list)), key=lambda i: len(ids_list[i]))
    first_last = np.zeros((len(ids_list), 768), dtype=np.float32)
    mean_last = np.zeros_like(first_last)
    first_mid = np.zeros_like(first_last)
    mean_mid = np.zeros_like(first_last)
    model = engine.run.model
    model.eval()
    rss = psutil.Process().memory_info().rss
    t0 = time.perf_counter()
    i = 0
    forwards = 0
    while i < len(order):
        batch, width = [], 0
        while i < len(order) and len(batch) < MAX_BATCH:
            j = order[i]
            w = max(width, len(ids_list[j]))
            if batch and (len(batch) + 1) * w > TOKEN_BUDGET:
                break
            batch.append(j)
            width = w
            i += 1
        x = np.zeros((len(batch), width), dtype=np.int64)
        m = np.zeros((len(batch), width), dtype=np.int64)
        for b, j in enumerate(batch):
            x[b, : len(ids_list[j])] = ids_list[j]
            m[b, : len(ids_list[j])] = 1
        with torch.no_grad():
            out = model.encoder(
                input_ids=torch.from_numpy(x),
                attention_mask=torch.from_numpy(m),
                output_hidden_states=True,
            )
        forwards += 1
        rss = max(rss, psutil.Process().memory_info().rss)
        hs = out.hidden_states
        for b, j in enumerate(batch):
            n = len(ids_list[j])
            s, e = spans[j]
            e = min(e, n)
            last = hs[-1][b, :n]
            mid = hs[MID_LAYER][b, :n]
            first_last[j] = last[0].cpu().numpy()
            mean_last[j] = last[s + 1:e].mean(0).cpu().numpy()
            first_mid[j] = mid[0].cpu().numpy()
            mean_mid[j] = mid[s + 1:e].mean(0).cpu().numpy()
    return {
        "first_last": first_last,
        "mean_last": mean_last,
        "first_mid": first_mid,
        "mean_mid": mean_mid,
        "kept": list(range(len(texts))),
        "valid": [not t for t in truncated],
        "n_truncated": int(sum(truncated)),
        "n_tokens": np.asarray([len(x) for x in ids_list], dtype=np.int32),
        "seconds": round(time.perf_counter() - t0, 2),
        "forwards": forwards,
        "peak_rss_mb": round(rss / 2**20, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="code_vela,findver_vela")
    ap.add_argument("--max-per-split", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    torch.set_num_threads(2)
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

    adapter = VelaAdapter().load(device="cpu")
    engine = adapter._agent.vela2_engine
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repo_commit": git_sha(),
        "model": "vela",
        "revision": adapter.revision,
        "weights": adapter._weights,
        "threads": 2,
        "mid_layer": MID_LAYER,
        "mid_layer_note": "hs[15] of 22 layers, fixed before the run; no layer search",
        "pooling": ["first_last", "mean_last", "first_mid", "mean_mid"],
        "mean_pool_span": "state/context content only; the [SEG_context] marker position is skipped",
        "first_token_note": "position 0 is BOS in this tokenizer; ModernBERT has no trained CLS",
        "input_request": {"state": "{'message': text}", "questions": {"q": "NOUL question only"}},
        "feature_source": "input-only forward; no NOUL/CHOICE answer is read",
        "token_budget": TOKEN_BUDGET,
        "max_batch": MAX_BATCH,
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
            adapter = ADAPTERS[task]
            if adapter.build_question(rows[0])["noul"] != adapter.build_question({"text": ""})["noul"]:
                raise ValueError(f"{cell}/{split}: NOUL question depends on the row; assembly assumption broken")
            texts = join_text(rows, load_text_rows(task, split))
            feats = pool_split(engine, texts, task)
            keep = feats["kept"]
            payload = {
                "first_last": feats["first_last"],
                "mean_last": feats["mean_last"],
                "first_mid": feats["first_mid"],
                "mean_mid": feats["mean_mid"],
                "n_tokens": feats["n_tokens"],
                "valid": np.asarray(feats["valid"], dtype=bool),
                "keys": np.asarray([rows[i]["key"] for i in keep], dtype=object),
                "groups": np.asarray([rows[i]["group_id"] for i in keep], dtype=object),
                "gold": np.asarray([bool(rows[i]["gold"]) for i in keep], dtype=bool),
                "noul_p": np.asarray([float(rows[i]["noul_p"]) for i in keep], dtype=np.float64),
                "switch_correct": np.asarray([bool(rows[i]["switch_correct"]) for i in keep], dtype=bool),
            }
            path = out_dir / f"vela_hidden_{cell}_{split}.npz"
            np.savez_compressed(path, **payload)
            manifest["cells"][cell][split] = {
                "n": len(keep),
                "n_truncated": feats["n_truncated"],
                "n_groups": len({rows[i]["group_id"] for i in keep}),
                "tokens_total": int(feats["n_tokens"].sum()),
                "tokens_max": int(feats["n_tokens"].max()) if keep else 0,
                "seconds": feats["seconds"],
                "forwards": feats["forwards"],
                "peak_rss_mb": feats["peak_rss_mb"],
                "file": path.relative_to(ROOT).as_posix(),
                "cache": cache_path(cell, split).relative_to(ROOT).as_posix(),
            }
            print(f"{cell}/{split}: n={len(keep)} truncated={feats['n_truncated']} "
                  f"seconds={feats['seconds']} peak_rss_mb={feats['peak_rss_mb']} -> {path.name}")
    manifest_path = out_dir / "vela_hidden_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
