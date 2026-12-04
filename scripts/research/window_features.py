"""Method M6 features: in-box token pooling from a 2x window (inference only).

For every frozen backbone and every three-finding lesion (VinDr: window2 cache; CMMD: ctx2_224), one forward
pass over the 224 px window gives patch tokens on a g x g grid. Pooled vectors (float32):
  cls    class token
  wmean  mean of all patch tokens of the window (= a plain context crop)
  zin    mean of tokens whose cell centre lies inside the lesion box
  zring  mean of tokens whose cell centre lies outside the box but within RING_MM of it (thin surround)
Output: data/cache/research_2026_09/window2/feat_{backbone}.pt with {"vindr": {...}, "cmmd": {...}}.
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

RING_MM = 3.0
CMMD_SPACING = 0.0941


def masks(rects: list[tuple], boxes: list[tuple], spacing: list[float], grid: int, ring_mm: float = RING_MM) -> tuple[torch.Tensor, torch.Tensor]:
    """Boolean [N, g*g] masks of tokens inside the box and in the thin ring around it."""
    inside = torch.zeros(len(rects), grid * grid, dtype=torch.bool)
    ring = torch.zeros_like(inside)
    centres = (np.arange(grid) + 0.5) / grid
    for n, ((cx1, cy1, cx2, cy2), (bx1, by1, bx2, by2), sp) in enumerate(zip(rects, boxes, spacing)):
        cw, ch = cx2 - cx1, cy2 - cy1
        xs = cx1 + centres * cw          # token centre in original pixels
        ys = cy1 + centres * ch
        X, Y = np.meshgrid(xs, ys)
        dx = np.maximum(np.maximum(bx1 - X, X - bx2), 0)
        dy = np.maximum(np.maximum(by1 - Y, Y - by2), 0)
        dist_mm = np.hypot(dx, dy) * sp
        ins = (X >= bx1) & (X <= bx2) & (Y >= by1) & (Y <= by2)
        if not ins.any():  # tiny box: take the token nearest to the box centre
            k = np.argmin(np.hypot(X - (bx1 + bx2) / 2, Y - (by1 + by2) / 2))
            ins.flat[k] = True
        rg = (~ins) & (dist_mm <= ring_mm)
        if not rg.any():  # coarse grid: take the tokens adjacent to the box
            rg = (~ins) & (dist_mm <= dist_mm[~ins].min() + 1e-6)
        inside[n] = torch.from_numpy(ins.reshape(-1))
        ring[n] = torch.from_numpy(rg.reshape(-1))
    return inside, ring


@torch.inference_mode()
def pooled(model: Backbone, arr: np.ndarray, inside: torch.Tensor, ring: torch.Tensor, dev, batch: int = 32) -> dict[str, torch.Tensor]:
    out = {k: [] for k in ("cls", "wmean", "zin", "zring")}
    dtype = next(model.model.parameters()).dtype
    for s in range(0, arr.shape[0], batch):
        x = torch.from_numpy(np.ascontiguousarray(arr[s: s + batch])).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1).to(dev)
        x = ((x - model.mean.to(dev)) / model.std.to(dev)).to(dtype)
        tok = model.model.forward_features(x) if model.name in TIMM else model.model(pixel_values=x).last_hidden_state
        tok = tok.float()
        cls, pt = tok[:, 0], tok[:, model.n_prefix:]
        mi = inside[s: s + batch].to(dev).float().unsqueeze(-1)
        mr = ring[s: s + batch].to(dev).float().unsqueeze(-1)
        out["cls"].append(cls.cpu())
        out["wmean"].append(pt.mean(1).cpu())
        out["zin"].append(((pt * mi).sum(1) / mi.sum(1).clamp_min(1)).cpu())
        out["zring"].append(((pt * mr).sum(1) / mr.sum(1).clamp_min(1)).cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(TIMM) + ["rad_dino"])
    ap.add_argument("--ring-mm", type=float, default=RING_MM, help="ring width (sensitivity runs write feat_{b}_ring{mm}.pt)")
    args = ap.parse_args()
    suffix = "" if args.ring_mm == RING_MM else f"_ring{args.ring_mm:g}"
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
        path = WIN / f"feat_{name}{suffix}.pt"
        if path.exists():
            continue
        model = Backbone(name, 224).to(dev).eval()
        if name != "dinov3_l":
            model = model.half()
        with torch.inference_mode():
            probe = model.model.forward_features(torch.zeros(1, 3, 224, 224, device=dev, dtype=next(model.model.parameters()).dtype)) \
                if name in TIMM else model.model(pixel_values=torch.zeros(1, 3, 224, 224, device=dev, dtype=next(model.model.parameters()).dtype)).last_hidden_state
        grid = int(round((probe.shape[1] - model.n_prefix) ** 0.5))
        out = {}
        for tag, arr, rects, boxes, sp in (("vindr", v_arr, v_rect, v_box, v_sp), ("cmmd", c_arr, c_rect, c_box, [CMMD_SPACING] * len(c_box))):
            ins, rg = masks(rects, boxes, sp, grid, args.ring_mm)
            out[tag] = pooled(model, arr, ins, rg, dev)
            out[tag]["n_in"] = ins.sum(1)
            out[tag]["n_ring"] = rg.sum(1)
        out["vindr_keys"], out["cmmd_keys"], out["grid"] = keys, [b["box_id"] for b in c_rows], grid
        torch.save(out, path)
        print(f"{name}: grid {grid}, median tokens in box {out['vindr']['n_in'].float().median():.0f}, "
              f"ring {out['vindr']['n_ring'].float().median():.0f}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
