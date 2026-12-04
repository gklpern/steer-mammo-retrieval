"""Build a one-pass image cache for the 2026-09 research loop.

For every clean lesion-4 record and every YOLO26m Detector Negative (DN) candidate:

- global_224:       full mammogram resized to 224x224 (same transform as FullImageDataset)
- tight_224:        bbox crop (aspect stretched, identical to crop_mode="tight")
- square_224:       aspect-preserving square crop around the bbox centre (crop_mode="square_tight")
- tight_448:        tight crop at 448 for higher-resolution backbones
- self_rand_224:    same-size crop at a random in-breast location of the *same* image that does not
                    overlap the bbox (control for "any second patch of this breast")
- contra_224[9]:    3x3 grid of same-size crops from the contralateral breast (same study, same view,
                    opposite laterality) around the landmark-mapped location, horizontally flipped to
                    match the query orientation. Grid offsets are +-0.5 box size.
- contra_global_224: contralateral full image resized to 224.

Landmarks follow the two-landmark idea of Kooi & Karssemeijer (JMI 2017): chest-wall side and
nipple (farthest breast point from the chest wall). A query box centre is expressed as
(depth fraction from chest wall, vertical offset from nipple normalised by breast height) and
mapped into the contralateral image. No bbox from the contralateral breast is ever used.
"""
from __future__ import annotations

import argparse
import zlib
import csv
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "scripts" / "eval"))
sys.path.append(str(ROOT / "scripts" / "train"))

from zero_shot_roi_retrieval import clip_box, find_dicom, load_records, read_dicom_uint8  # noqa: E402

RAW = ROOT / "data" / "raw" / "dataset" / (
    "vindr-mammo-a-large-scale-benchmark-dataset-for-computer-aided-detection-and-diagnosis-in-full-field-digital-mammography-1.0.0"
)
IMAGES_ROOT = RAW / "images"
AUDIT = ROOT / "results" / "dataset_audit" / "vindr_original_finding_audit"
SPLIT_CSV = AUDIT / "study_split_official_test_v1.csv"
NEG_CSV = ROOT / "results" / "detection" / "yolo26m_vindr_chinese" / "full_no_finding_conf045_official_test_split.csv"
LABELS4 = ["Mass", "Suspicious Calcification", "Focal Asymmetry", "Architectural Distortion"]
GRID = [(-0.5, -0.5), (0.0, -0.5), (0.5, -0.5), (-0.5, 0.0), (0.0, 0.0), (0.5, 0.0), (-0.5, 0.5), (0.0, 0.5), (0.5, 0.5)]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def collect_records() -> list[dict[str, object]]:
    breast = {r["image_id"]: r for r in read_rows(ROOT / "data" / "metadata" / "breast-level_annotations.csv")}
    by_key = {(r["study_id"], r["laterality"], r["view_position"]): r["image_id"] for r in breast.values()}
    out: list[dict[str, object]] = []
    for rec in load_records(AUDIT / "lesions.csv", SPLIT_CSV, None):
        labels = [x for x in rec.finding_categories if x in LABELS4]
        if not labels:
            continue
        out.append({
            "key": rec.bbox_id, "kind": "lesion", "split": rec.split, "study_id": rec.study_id,
            "patient_id": rec.patient_id, "image_id": rec.image_id, "finding_categories": "|".join(labels),
            "birads": rec.birads, "x_min": rec.x_min, "y_min": rec.y_min, "x_max": rec.x_max, "y_max": rec.y_max,
            "detector_confidence": "",
        })
    # Detector Negative candidates (YOLO on No-Finding images) belong to an earlier study and are not used by STEER;
    # they are appended after the lesions, so the lesion indices of the cache do not depend on them.
    neg_rows = read_rows(NEG_CSV) if NEG_CSV.exists() else []
    counters: dict[str, int] = defaultdict(int)
    for row in neg_rows:
        split = row["split"]
        idx = counters[split]
        counters[split] += 1
        out.append({
            # identical naming to evaluate_mass_calc_with_negative_retrieval.load_negative_records
            "key": f"detneg_{split}_{idx:07d}", "kind": "detector_negative", "split": split,
            "study_id": row.get("study_id") or row["patient_id"], "patient_id": row.get("patient_id") or row["study_id"],
            "image_id": row["image_id"], "finding_categories": "", "birads": row.get("breast_birads", ""),
            "x_min": float(row["x_min"]), "y_min": float(row["y_min"]), "x_max": float(row["x_max"]), "y_max": float(row["y_max"]),
            "detector_confidence": row.get("confidence", ""),
        })
    for rec in out:
        b = breast.get(str(rec["image_id"]), {})
        lat, view = b.get("laterality", ""), b.get("view_position", "")
        rec["laterality"], rec["view"] = lat, view
        rec["breast_density"] = b.get("breast_density", "")
        other = {"L": "R", "R": "L"}.get(lat, "")
        rec["contra_image_id"] = by_key.get((b.get("study_id", ""), other, view), "")
    return out


def landmarks(image: np.ndarray) -> dict[str, float]:
    small = image[::8, ::8]
    mask = small > 15
    lab, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        mask = lab == (1 + int(np.argmax(sizes)))
    h, w = mask.shape
    band = max(1, w // 10)
    chest_left = mask[:, :band].sum() >= mask[:, -band:].sum()
    std = mask if chest_left else mask[:, ::-1]
    rows = np.where(std.any(1))[0]
    if len(rows) == 0:
        return {"chest_left": float(chest_left), "nipple_x": w * 4.0, "nipple_y": h * 4.0, "top": 0.0, "bottom": h * 8.0}
    extent = np.array([np.where(std[r])[0].max() if std[r].any() else 0 for r in range(h)])
    nipple_x = extent.max()
    near = np.where(extent >= 0.97 * nipple_x)[0]
    nipple_y = float(np.median(near))
    return {
        "chest_left": float(chest_left),
        "nipple_x": float(nipple_x * 8 + 4),
        "nipple_y": nipple_y * 8 + 4,
        "top": float(rows.min() * 8),
        "bottom": float(rows.max() * 8 + 8),
        "width": float(image.shape[1]),
    }


def std_x(x: float, lm: dict[str, float]) -> float:
    return x if lm["chest_left"] else lm["width"] - x


def map_point(cx: float, cy: float, src: dict[str, float], dst: dict[str, float]) -> tuple[float, float]:
    depth = std_x(cx, src) / max(src["nipple_x"], 1.0)
    height_src = max(src["bottom"] - src["top"], 1.0)
    height_dst = max(dst["bottom"] - dst["top"], 1.0)
    dy = (cy - src["nipple_y"]) / height_src
    xs = depth * dst["nipple_x"]
    x = xs if dst["chest_left"] else dst["width"] - xs
    return x, dst["nipple_y"] + dy * height_dst


def crop_resize(image: np.ndarray, x1: float, y1: float, x2: float, y2: float, size: int, flip: bool = False) -> np.ndarray:
    h, w = image.shape
    x1i = int(np.floor(max(0, min(w - 1, x1))))
    y1i = int(np.floor(max(0, min(h - 1, y1))))
    x2i = int(np.ceil(max(x1i + 1, min(w, x2))))
    y2i = int(np.ceil(max(y1i + 1, min(h, y2))))
    crop = Image.fromarray(image[y1i:y2i, x1i:x2i], mode="L").resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(crop, dtype=np.uint8)
    return arr[:, ::-1].copy() if flip else arr


class _Box:
    def __init__(self, rec: dict[str, object]):
        self.x_min, self.y_min, self.x_max, self.y_max = (float(rec[k]) for k in ("x_min", "y_min", "x_max", "y_max"))


def process_study(task: tuple[str, list[tuple[int, dict[str, object]]]]):
    study_id, items = task
    cache: dict[str, np.ndarray] = {}

    def get(image_id: str) -> np.ndarray:
        if image_id not in cache:
            cache[image_id] = read_dicom_uint8(find_dicom(IMAGES_ROOT, study_id, image_id))
        return cache[image_id]

    lm_cache: dict[str, dict[str, float]] = {}
    results = []
    for idx, rec in items:
        rng = np.random.default_rng(zlib.crc32(str(rec["key"]).encode()))
        img = get(str(rec["image_id"]))
        h, w = img.shape
        box = _Box(rec)
        out: dict[str, object] = {}
        out["global_224"] = np.asarray(Image.fromarray(img, mode="L").resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)
        x1, y1, x2, y2 = clip_box(box, w, h, 0.0, square=False)
        out["tight_224"] = crop_resize(img, x1, y1, x2, y2, 224)
        out["tight_448"] = crop_resize(img, x1, y1, x2, y2, 448)
        sx1, sy1, sx2, sy2 = clip_box(box, w, h, 0.0, square=True)
        out["square_224"] = crop_resize(img, sx1, sy1, sx2, sy2, 224)
        bw, bh = box.x_max - box.x_min, box.y_max - box.y_min
        cx, cy = (box.x_min + box.x_max) / 2, (box.y_min + box.y_max) / 2
        if rec["image_id"] not in lm_cache:
            lm_cache[str(rec["image_id"])] = landmarks(img)
        lm = lm_cache[str(rec["image_id"])]
        # random same-image in-breast patch not overlapping the bbox
        small = img[::8, ::8] > 15
        ys, xs = np.where(small)
        chosen = (cx, cy)
        for _ in range(200):
            j = rng.integers(0, len(ys)) if len(ys) else 0
            px, py = (xs[j] * 8 + 4, ys[j] * 8 + 4) if len(ys) else (w / 2, h / 2)
            if abs(px - cx) > bw and abs(py - cy) > bh * 0.5 or abs(py - cy) > bh and abs(px - cx) > bw * 0.5:
                chosen = (px, py)
                break
        out["self_rand_224"] = crop_resize(img, chosen[0] - bw / 2, chosen[1] - bh / 2, chosen[0] + bw / 2, chosen[1] + bh / 2, 224)
        contra_id = str(rec.get("contra_image_id", ""))
        info = {"lm_chest_left": lm["chest_left"], "lm_nipple_x": lm["nipple_x"], "lm_nipple_y": lm["nipple_y"],
                "lm_top": lm["top"], "lm_bottom": lm["bottom"], "self_rand_cx": chosen[0], "self_rand_cy": chosen[1]}
        if contra_id:
            try:
                cimg = get(contra_id)
            except FileNotFoundError:
                cimg = None
        else:
            cimg = None
        if cimg is not None:
            if contra_id not in lm_cache:
                lm_cache[contra_id] = landmarks(cimg)
            clm = lm_cache[contra_id]
            mx, my = map_point(cx, cy, lm, clm)
            # flip so that the contralateral crop has the query's orientation
            flip = bool(lm["chest_left"] != clm["chest_left"])
            grid = []
            for gx, gy in GRID:
                # offsets are defined in query orientation; mirror x-offset into contralateral coordinates
                ox = gx * bw * (-1 if flip else 1)
                gxc, gyc = mx + ox, my + gy * bh
                grid.append(crop_resize(cimg, gxc - bw / 2, gyc - bh / 2, gxc + bw / 2, gyc + bh / 2, 224, flip=flip))
            out["contra_224"] = np.stack(grid)
            out["contra_global_224"] = np.asarray(
                Image.fromarray(cimg[:, ::-1] if flip else cimg, mode="L").resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)
            info.update({"contra_ok": 1, "contra_cx": mx, "contra_cy": my, "contra_flip": int(flip)})
        else:
            out["contra_224"] = np.zeros((9, 224, 224), dtype=np.uint8)
            out["contra_global_224"] = np.zeros((224, 224), dtype=np.uint8)
            info.update({"contra_ok": 0})
        info["image_h"], info["image_w"] = h, w
        results.append((idx, out, info))
    return results


SHAPES = {
    "global_224": (224, 224), "tight_224": (224, 224), "tight_448": (448, 448), "square_224": (224, 224),
    "self_rand_224": (224, 224), "contra_224": (9, 224, 224), "contra_global_224": (224, 224),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "cache" / "research_2026_09")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    records = collect_records()
    if args.limit:
        records = records[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    n = len(records)
    arrays = {k: np.lib.format.open_memmap(args.out / f"{k}.partial.npy", mode="w+", dtype=np.uint8, shape=(n, *s)) for k, s in SHAPES.items()}
    by_study: dict[str, list[tuple[int, dict[str, object]]]] = defaultdict(list)
    for i, rec in enumerate(records):
        by_study[str(rec["study_id"])].append((i, rec))
    tasks = sorted(by_study.items())
    done = 0
    with Pool(args.workers) as pool:
        for results in pool.imap_unordered(process_study, tasks, chunksize=2):
            for idx, out, info in results:
                for k, arr in out.items():
                    arrays[k][idx] = arr
                records[idx].update(info)
                done += 1
            if done % 200 < len(results):
                print(f"[cache] {done}/{n}", flush=True)
    for k, arr in arrays.items():
        arr.flush()
        del arr
    arrays.clear()
    for k in SHAPES:
        (args.out / f"{k}.partial.npy").replace(args.out / f"{k}.npy")
    keys: list[str] = ["cache_index"]
    for rec in records:
        for key in rec:
            if key not in keys:
                keys.append(key)
    with (args.out / "records.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for i, rec in enumerate(records):
            writer.writerow(rec | {"cache_index": i})
    (args.out / "config.json").write_text(json.dumps({"n": n, "shapes": {k: list(v) for k, v in SHAPES.items()}, "grid": GRID}, indent=2))
    print(f"[cache] done n={n}", flush=True)


if __name__ == "__main__":
    main()
