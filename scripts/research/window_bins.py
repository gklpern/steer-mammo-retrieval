"""Radial token bands of the 2x context window (inputs of the zero-sum pooling family, methods M10-M12).

Per frozen backbone and lesion (VinDr window2 crops, CMMD ctx2_224 crops), one forward pass over the window; every
patch token gets a band from its centre's signed position relative to the lesion box:
  inside  (relative depth d = distance to the nearest box edge / half of the shorter box side)
     b0 core d >= .5, b1 middle .25 <= d < .5, b2 rim d < .25
  outside (distance to the box in mm)
     b3 (0, 1.5], b4 (1.5, 3], b5 (3, 5], b6 (5, 8], b7 > 8
If no token centre falls inside a small box, the token nearest to the box centre goes to b2.
Stored (float32): band sums S [N, 8, D], counts n [N, 8], window token mean mu [N, D] and std sd [N, D], CLS [N, D].
Band means m_b = S_b / n_b give any pooling that is linear in band means; CCP = mean(b0..b2) - mean(b3..b4) weighted by
counts (up to the ring fallback of window_features.py).
Output: data/cache/research_2026_09/window2/bins_{backbone}.pt
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from build_window_cache import OUT as WIN, crop_rect, window  # noqa: E402
from embed_frozen_backbones import TIMM, Backbone  # noqa: E402
from external_cmmd import CMMD, OUT as CMMD_DIR, read_csv  # noqa: E402
from task3 import L3, Task3  # noqa: E402

N_BANDS = 8
OUT_EDGES_MM = (1.5, 3.0, 5.0, 8.0)
CMMD_SPACING = 0.0941


def bands(rects, boxes, spacing, grid: int) -> torch.Tensor:
    """Band index [N, grid*grid] (int8) of every token."""
    out = torch.zeros(len(rects), grid * grid, dtype=torch.int8)
    centres = (np.arange(grid) + 0.5) / grid
    for n, ((cx1, cy1, cx2, cy2), (bx1, by1, bx2, by2), sp) in enumerate(zip(rects, boxes, spacing)):
        xs = cx1 + centres * (cx2 - cx1)
        ys = cy1 + centres * (cy2 - cy1)
        X, Y = np.meshgrid(xs, ys)
        ins = (X >= bx1) & (X <= bx2) & (Y >= by1) & (Y <= by2)
        if not ins.any():
            k = np.argmin(np.hypot(X - (bx1 + bx2) / 2, Y - (by1 + by2) / 2))
            ins.flat[k] = True
        half = max(min(bx2 - bx1, by2 - by1) / 2, 1e-6)
        depth = np.minimum.reduce([X - bx1, bx2 - X, Y - by1, by2 - Y]) / half
        dx = np.maximum(np.maximum(bx1 - X, X - bx2), 0)
        dy = np.maximum(np.maximum(by1 - Y, Y - by2), 0)
        dist = np.hypot(dx, dy) * sp
        b = np.full(X.shape, 7, dtype=np.int8)
        for i, e in enumerate(OUT_EDGES_MM[::-1]):   # 8, 5, 3, 1.5 -> bands 6, 5, 4, 3
            b[dist <= e] = 6 - i
        b[ins & (depth < 0.25)] = 2
        b[ins & (depth >= 0.25) & (depth < 0.5)] = 1
        b[ins & (depth >= 0.5)] = 0
        out[n] = torch.from_numpy(b.reshape(-1))
    return out


@torch.inference_mode()
def pooled(model: Backbone, arr: np.ndarray, band: torch.Tensor, dev, batch: int = 32) -> dict[str, torch.Tensor]:
    S, cnt, mu, sd, cls = [], [], [], [], []
    dtype = next(model.model.parameters()).dtype
    for s in range(0, arr.shape[0], batch):
        x = torch.from_numpy(np.ascontiguousarray(arr[s: s + batch])).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1).to(dev)
        x = ((x - model.mean.to(dev)) / model.std.to(dev)).to(dtype)
        tok = model.model.forward_features(x) if model.name in TIMM else model.model(pixel_values=x).last_hidden_state
        tok = tok.float()
        pt = tok[:, model.n_prefix:]
        oh = torch.nn.functional.one_hot(band[s: s + batch].long().to(dev), N_BANDS).float()   # [b, T, 8]
        S.append(torch.einsum("btk,btd->bkd", oh, pt).cpu())
        cnt.append(oh.sum(1).cpu())
        mu.append(pt.mean(1).cpu())
        sd.append(pt.std(1).cpu())
        cls.append(tok[:, 0].cpu())
    return {"S": torch.cat(S), "n": torch.cat(cnt), "mu": torch.cat(mu), "sd": torch.cat(sd), "cls": torch.cat(cls)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(TIMM) + ["rad_dino"])
    args = ap.parse_args()
    dev = torch.device("cuda")
    task = Task3()
    rec_idx = task.idx["train"] + task.idx["val"] + task.idx["test"]
    keys = [task.records[i]["key"] for i in rec_idx]
    meta = {r["key"]: r for r in csv.DictReader((WIN / "meta.csv").open(encoding="utf-8"))}
    v_rect = [tuple(float(meta[k][c]) for c in ("crop_x1", "crop_y1", "crop_x2", "crop_y2")) for k in keys]
    v_box = [tuple(float(meta[k][c]) for c in ("box_x1", "box_y1", "box_x2", "box_y2")) for k in keys]
    v_sp = [float(meta[k]["spacing_mm"]) for k in keys]
    v_arr = np.load(WIN / "window_224.npy", mmap_mode="r")
    cm = CMMD()
    keep = [i for i, m in enumerate(cm.metas) if m["finding_categories"] in L3]
    img_meta = {r["image_id"]: r for r in read_csv(CMMD_DIR / "images_meta.csv")}
    c_rows = [cm.rows[i] for i in keep]
    c_box = [tuple(float(b[c]) for c in ("x_min", "y_min", "x_max", "y_max")) for b in c_rows]
    c_rect = [crop_rect(*window(bx), int(float(img_meta[b["image_id"]]["img_w"])), int(float(img_meta[b["image_id"]]["img_h"])))
              for bx, b in zip(c_box, c_rows)]
    c_arr = np.load(CMMD_DIR / "ctx2_224.npy", mmap_mode="r")[[cm.box_index[i] for i in keep]]
    for name in args.models:
        path = WIN / f"bins_{name}.pt"
        if path.exists():
            continue
        model = Backbone(name, 224).to(dev).eval()
        if name != "dinov3_l":
            model = model.half()
        with torch.inference_mode():
            z = torch.zeros(1, 3, 224, 224, device=dev, dtype=next(model.model.parameters()).dtype)
            probe = model.model.forward_features(z) if name in TIMM else model.model(pixel_values=z).last_hidden_state
        grid = int(round((probe.shape[1] - model.n_prefix) ** 0.5))
        out = {"vindr_keys": keys, "cmmd_keys": [b["box_id"] for b in c_rows], "grid": grid}
        for tag, arr, rects, boxes, sp in (("vindr", v_arr, v_rect, v_box, v_sp), ("cmmd", c_arr, c_rect, c_box, [CMMD_SPACING] * len(c_box))):
            band = bands(rects, boxes, sp, grid)
            out[tag] = pooled(model, arr, band, dev)
        torch.save(out, path)
        med = out["vindr"]["n"].median(0).values.tolist()
        print(f"{name}: grid {grid}, median tokens per band (VinDr) {[int(x) for x in med]}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
