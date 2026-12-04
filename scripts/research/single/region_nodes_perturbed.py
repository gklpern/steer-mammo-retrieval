"""Frozen region nodes for the perturbed query boxes of EXP44 (VinDr test), so that S4 models can be tested for box
robustness with nodes that follow the user's box. Same band rules as window_bins.py and the same node definitions as
region_nodes.py; the own-view global node does not depend on the box.
Output: data/cache/research_2026_09/ft/nodes_dinov2_b_perturbed.pt  {pert: {"bands", "glob", "mask"}}
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from region_nodes import nodes  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
from build_perturbed_cache import OUT as PERT, PERTS  # noqa: E402
from embed_frozen_backbones import Backbone  # noqa: E402
from exp10_final_system import feats_all  # noqa: E402
from rcache import CACHE  # noqa: E402
from task3 import Task3  # noqa: E402
from window_bins import bands, pooled  # noqa: E402


def main() -> None:
    dev = torch.device("cuda")
    t = Task3()
    keys = [t.records[i]["key"] for i in t.idx["test"]]
    glob = feats_all("dinov2_b")["global_224"][t.idx["test"]]
    model = Backbone("dinov2_b", 224).to(dev).eval().half()
    out = {}
    for p in PERTS:
        rows = list(csv.DictReader((PERT / f"meta_{p}.csv").open(encoding="utf-8")))
        assert [r["key"] for r in rows] == keys
        rects = [tuple(float(r[c]) for c in ("crop_x1", "crop_y1", "crop_x2", "crop_y2")) for r in rows]
        boxes = [tuple(float(r[c]) for c in ("box_x1", "box_y1", "box_x2", "box_y2")) for r in rows]
        sp = [float(r["spacing_mm"]) for r in rows]
        arr = np.load(PERT / f"{p}_window_224.npy")
        pb = pooled(model, arr, bands(rects, boxes, sp, 16), dev)
        out[p] = nodes(pb["S"], pb["n"], glob)
        print(p, "node availability", out[p]["mask"].mean(0).numpy().round(3).tolist(), flush=True)
    out["keys"] = keys
    torch.save(out, CACHE / "ft" / "nodes_dinov2_b_perturbed.pt")


if __name__ == "__main__":
    main()
