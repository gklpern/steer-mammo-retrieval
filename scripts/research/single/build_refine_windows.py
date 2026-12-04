"""Evaluation windows for box refinement (S5), VinDr test lesions, CPU.

For every test lesion and query condition (orig = annotated box; exp1.25, exp1.5, shift = the user-like boxes of EXP44,
build_perturbed_cache.py), a square window of side 2 x the longer side of the condition's box, centred on it and clamped
to the image, is stored at 640 px. The query crop (the condition's box) and a refined crop (the box predicted by the
model) are both cut from this window, so refined and unrefined queries share one image source.
Output: data/cache/research_2026_09/ft/refine_{cond}_640.npy and refine_meta_{cond}.csv
        (key, crop rect, condition box, true box)
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from build_perturbed_cache import PERTS, perturb  # noqa: E402
from build_research_cache import IMAGES_ROOT, crop_resize  # noqa: E402
from build_window_cache import crop_rect, window  # noqa: E402
from rcache import CACHE  # noqa: E402
from task3 import Task3  # noqa: E402
from zero_shot_roi_retrieval import find_dicom, read_dicom_uint8  # noqa: E402

OUT = CACHE / "ft"
SIZE = 640
CONDS = {"orig": (1.0, 0.0), **PERTS}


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
        for name, (sc, sh) in CONDS.items():
            pb = perturb(box, sc, sh)
            wx = window(pb, 2.0)
            res[name] = (crop_resize(img, *wx, SIZE), crop_rect(*wx, w, h), pb)
        out.append((pos, box, res))
    return out


def main() -> None:
    t = Task3()
    recs = [t.records[i] for i in t.idx["test"]]
    by_study = defaultdict(list)
    for pos, r in enumerate(recs):
        by_study[str(r["study_id"])].append((pos, r))
    arrs = {c: np.zeros((len(recs), SIZE, SIZE), np.uint8) for c in CONDS}
    meta = {c: [None] * len(recs) for c in CONDS}
    with Pool(6) as pool:
        for res in pool.imap_unordered(process, list(by_study.items()), chunksize=4):
            for pos, box, d in res:
                for c, (crop, rect, pb) in d.items():
                    arrs[c][pos] = crop
                    meta[c][pos] = (rect, pb, box)
    for c in CONDS:
        np.save(OUT / f"refine_{c}_640.npy", arrs[c])
        with (OUT / f"refine_meta_{c}.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["key", "crop_x1", "crop_y1", "crop_x2", "crop_y2", "qbox_x1", "qbox_y1", "qbox_x2", "qbox_y2",
                         "box_x1", "box_y1", "box_x2", "box_y2"])
            for r, (rect, pb, box) in zip(recs, meta[c]):
                wr.writerow([r["key"], *rect, *pb, *box])
    print("done", len(recs), list(CONDS), flush=True)


if __name__ == "__main__":
    main()
