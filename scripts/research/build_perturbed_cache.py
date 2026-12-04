"""Perturbed query boxes for the box-robustness test (EXP44), VinDr test lesions only, CPU.

A user-drawn box is rarely as tight as the curated annotation. For every VinDr test lesion of the three-finding task,
the query box is perturbed and both crops of the final system are rebuilt from the DICOM:
  exp1.25   box scaled by 1.25 around its centre
  exp1.5    box scaled by 1.5
  shift     box moved by +15% of its width and +15% of its height (same size)
tight crop = perturbed box clipped to the image, resized to 224 (as build_research_cache); window = square of side 2 x
the longer side of the perturbed box, clamped (as build_window_cache). The gallery keeps the original boxes.
Output: data/cache/research_2026_09/perturbed/{pert}_tight_224.npy, {pert}_window_224.npy, meta_{pert}.csv
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
from build_research_cache import IMAGES_ROOT, crop_resize  # noqa: E402
from build_window_cache import crop_rect, window  # noqa: E402
from featlib import META_CSV  # noqa: E402
from rcache import CACHE  # noqa: E402
from task3 import Task3  # noqa: E402
from zero_shot_roi_retrieval import find_dicom, read_dicom_uint8  # noqa: E402

OUT = CACHE / "perturbed"
PERTS = {"exp1.25": (1.25, 0.0), "exp1.5": (1.5, 0.0), "shift": (1.0, 0.15)}


def perturb(box, scale: float, shift: float) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2 + shift * w, (y1 + y2) / 2 + shift * h
    return cx - scale * w / 2, cy - scale * h / 2, cx + scale * w / 2, cy + scale * h / 2


def process(task):
    study_id, items = task
    cache, out = {}, []
    for pos, rec in items:
        iid = str(rec["image_id"])
        if iid not in cache:
            cache[iid] = read_dicom_uint8(find_dicom(IMAGES_ROOT, study_id, iid))
        img = cache[iid]
        h, w = img.shape
        box = (float(rec["x_min"]), float(rec["y_min"]), float(rec["x_max"]), float(rec["y_max"]))
        res = {}
        for name, (sc, sh) in PERTS.items():
            pb = perturb(box, sc, sh)
            tb = (max(0.0, pb[0]), max(0.0, pb[1]), min(float(w), pb[2]), min(float(h), pb[3]))
            wx = window(pb)
            res[name] = (crop_resize(img, *tb, 224), crop_resize(img, *wx, 224), crop_rect(*wx, w, h), pb)
        out.append((pos, res))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    task = Task3()
    recs = [task.records[i] for i in task.idx["test"]]
    spacing = {}
    with META_CSV.open(encoding="utf-8") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        j = hdr.index("Imager Pixel Spacing")
        for row in rd:
            try:
                spacing[row[0]] = float(row[j].strip("[]").split(",")[0])
            except ValueError:
                pass
    by_study = defaultdict(list)
    for pos, r in enumerate(recs):
        by_study[str(r["study_id"])].append((pos, r))
    arrs = {n: {"tight": np.zeros((len(recs), 224, 224), np.uint8), "window": np.zeros((len(recs), 224, 224), np.uint8)} for n in PERTS}
    meta = {n: [None] * len(recs) for n in PERTS}
    with Pool(6) as pool:
        for res in pool.imap_unordered(process, list(by_study.items()), chunksize=4):
            for pos, d in res:
                for n, (tc, wc, rect, pb) in d.items():
                    arrs[n]["tight"][pos], arrs[n]["window"][pos] = tc, wc
                    meta[n][pos] = (rect, pb)
    for n in PERTS:
        np.save(OUT / f"{n}_tight_224.npy", arrs[n]["tight"])
        np.save(OUT / f"{n}_window_224.npy", arrs[n]["window"])
        with (OUT / f"meta_{n}.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["key", "crop_x1", "crop_y1", "crop_x2", "crop_y2", "box_x1", "box_y1", "box_x2", "box_y2", "spacing_mm"])
            for r, (rect, pb) in zip(recs, meta[n]):
                wr.writerow([r["key"], *rect, *pb, spacing.get(str(r["image_id"]), 0.085)])
    print("done", {n: len(recs) for n in PERTS}, flush=True)


if __name__ == "__main__":
    main()
