"""Window crops for method M6 (in-box token pooling), three-finding VinDr lesions, CPU only.

For every task lesion: an aspect-preserving square window of side 2 x max(box w, h) centred on the box, cut
from the DICOM with the research-cache window/crop code and resized to 224. The window is clamped to the image
like `crop_resize`, so the stored metadata gives the actual crop rectangle and the box inside it.
Outputs (data/cache/research_2026_09/window2/): window_224.npy, meta.csv (key, crop x1 y1 x2 y2, box, spacing).
CMMD uses its existing ctx2_224 crops (same geometry: square_box(scale=2) + crop_resize clamping).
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
from featlib import META_CSV  # noqa: E402
from rcache import CACHE  # noqa: E402
from task3 import Task3  # noqa: E402
from zero_shot_roi_retrieval import find_dicom, read_dicom_uint8  # noqa: E402

OUT = CACHE / "window2"
SCALE = 2.0


def crop_rect(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> tuple[int, int, int, int]:
    """Integer crop rectangle actually used by crop_resize (same clamping)."""
    x1i = int(np.floor(max(0, min(w - 1, x1))))
    y1i = int(np.floor(max(0, min(h - 1, y1))))
    x2i = int(np.ceil(max(x1i + 1, min(w, x2))))
    y2i = int(np.ceil(max(y1i + 1, min(h, y2))))
    return x1i, y1i, x2i, y2i


def window(box: tuple[float, float, float, float], scale: float = SCALE) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = scale * max(x2 - x1, y2 - y1) / 2
    return cx - half, cy - half, cx + half, cy + half


def process(task):
    study_id, items = task
    cache = {}
    out = []
    for pos, rec in items:
        iid = str(rec["image_id"])
        if iid not in cache:
            cache[iid] = read_dicom_uint8(find_dicom(IMAGES_ROOT, study_id, iid))
        img = cache[iid]
        h, w = img.shape
        box = (float(rec["x_min"]), float(rec["y_min"]), float(rec["x_max"]), float(rec["y_max"]))
        wx1, wy1, wx2, wy2 = window(box)
        crop = crop_resize(img, wx1, wy1, wx2, wy2, 224)
        out.append((pos, crop, crop_rect(wx1, wy1, wx2, wy2, w, h)))
    return out


def main() -> None:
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
    arr = np.zeros((len(recs), 224, 224), dtype=np.uint8)
    rects = [None] * len(recs)
    with Pool(8) as pool:
        for n, res in enumerate(pool.imap_unordered(process, list(by_study.items()), chunksize=4), 1):
            for pos, crop, rect in res:
                arr[pos] = crop
                rects[pos] = rect
            if n % 200 == 0:
                print(f"[window] {n}/{len(by_study)} studies", flush=True)
    np.save(OUT / "window_224.npy", arr)
    with (OUT / "meta.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["key", "crop_x1", "crop_y1", "crop_x2", "crop_y2", "box_x1", "box_y1", "box_x2", "box_y2", "spacing_mm"])
        for r, rect in zip(recs, rects):
            wr.writerow([r["key"], *rect, r["x_min"], r["y_min"], r["x_max"], r["y_max"], spacing.get(str(r["image_id"]), 0.085)])
    print(f"[window] done {len(recs)} crops", flush=True)


if __name__ == "__main__":
    main()
