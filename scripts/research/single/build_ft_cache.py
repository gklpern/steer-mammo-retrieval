"""Crop cache for end-to-end fine-tuning of one encoder (single-model phase, 2026-09-29), CPU only.

For every three-finding VinDr lesion (train/val/test) a square window of side 1.8 x the longer box side, centred on the
box and clamped to the image like crop_resize, is cut from the DICOM and stored at 448 px. The training augmentation
cuts a jittered box (scale 0.85-1.3, shift up to 15% of the box) from this window and stretches it to 224 x 224, which
reproduces the tight-crop protocol at zero jitter while simulating user-drawn boxes.
Output: data/cache/research_2026_09/ft/window18_448.npy (uint8) and meta.csv (key, crop rect, box, spacing).
Other windows (S5, box refinement): --scale 2.4 --size 640 -> window24_640.npy and meta_window24_640.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from build_research_cache import IMAGES_ROOT, crop_resize  # noqa: E402
from build_window_cache import crop_rect, window  # noqa: E402
from featlib import META_CSV  # noqa: E402
from rcache import CACHE  # noqa: E402
from task3 import Task3  # noqa: E402
from zero_shot_roi_retrieval import find_dicom, read_dicom_uint8  # noqa: E402

OUT = CACHE / "ft"
SCALE, SIZE = 1.8, 448


def process(task):
    study_id, items, scale, size = task
    cache, out = {}, []
    for pos, rec in items:
        iid = str(rec["image_id"])
        if iid not in cache:
            cache[iid] = read_dicom_uint8(find_dicom(IMAGES_ROOT, study_id, iid))
        img = cache[iid]
        h, w = img.shape
        box = (float(rec["x_min"]), float(rec["y_min"]), float(rec["x_max"]), float(rec["y_max"]))
        wx = window(box, scale)
        out.append((pos, crop_resize(img, *wx, size), crop_rect(*wx, w, h)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=SCALE)
    ap.add_argument("--size", type=int, default=SIZE)
    a = ap.parse_args()
    name = "window18_448" if (a.scale, a.size) == (SCALE, SIZE) else f"window{int(round(a.scale * 10))}_{a.size}"
    meta_name = "meta.csv" if name == "window18_448" else f"meta_{name}.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    task = Task3()
    rec_idx = task.idx["train"] + task.idx["val"] + task.idx["test"]
    recs = [task.records[i] for i in rec_idx]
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
    arr = np.zeros((len(recs), a.size, a.size), dtype=np.uint8)
    rects = [None] * len(recs)
    with Pool(6) as pool:
        for res in pool.imap_unordered(process, [(k, v, a.scale, a.size) for k, v in by_study.items()], chunksize=4):
            for pos, crop, rect in res:
                arr[pos], rects[pos] = crop, rect
    np.save(OUT / f"{name}.npy", arr)
    with (OUT / meta_name).open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["key", "crop_x1", "crop_y1", "crop_x2", "crop_y2", "box_x1", "box_y1", "box_x2", "box_y2", "spacing_mm"])
        for r, rect in zip(recs, rects):
            wr.writerow([r["key"], *rect, r["x_min"], r["y_min"], r["x_max"], r["y_max"], spacing.get(str(r["image_id"]), 0.085)])
    print("done", len(recs), flush=True)


if __name__ == "__main__":
    main()
