"""Window cache of the focal-asymmetry-only TRAIN lesions (S14 auxiliary data), same geometry as build_ft_cache.py
(1.8x window, 448 px). These lesions are never retrieval queries or gallery items; they only add training signal
(negatives for the three findings, BI-RADS for the suspicion axis, FA-FA relevance in the steer loss). CPU only.
Output: data/cache/research_2026_09/ft/window18_448_fa.npy and meta_fa.csv (key, crop rect, box, spacing, birads,
patient/study/image ids).
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
from build_ft_cache import OUT, SCALE, SIZE, process  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
from rcache import load_records  # noqa: E402

L3 = {"Mass", "Suspicious Calcification", "Architectural Distortion"}


def main() -> None:
    recs = [r for r in load_records() if r["kind"] == "lesion" and r["split"] == "train"
            and "Focal Asymmetry" in str(r["finding_categories"]).split("|")
            and not (set(str(r["finding_categories"]).split("|")) & L3)]
    by_study = defaultdict(list)
    for pos, r in enumerate(recs):
        by_study[str(r["study_id"])].append((pos, r))
    arr = np.zeros((len(recs), SIZE, SIZE), dtype=np.uint8)
    rects = [None] * len(recs)
    with Pool(6) as pool:
        for res in pool.imap_unordered(process, [(k, v, SCALE, SIZE) for k, v in by_study.items()], chunksize=4):
            for pos, crop, rect in res:
                arr[pos], rects[pos] = crop, rect
    np.save(OUT / "window18_448_fa.npy", arr)
    with (OUT / "meta_fa.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["key", "crop_x1", "crop_y1", "crop_x2", "crop_y2", "box_x1", "box_y1", "box_x2", "box_y2", "birads",
                     "patient_id", "study_id", "image_id"])
        for r, rect in zip(recs, rects):
            wr.writerow([r["key"], *rect, r["x_min"], r["y_min"], r["x_max"], r["y_max"], r["birads"], r["patient_id"], r["study_id"], r["image_id"]])
    print("done", len(recs), flush=True)


if __name__ == "__main__":
    main()
