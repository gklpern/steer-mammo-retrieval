"""CMMD external test set: crop cache and frozen-encoder features (zero-shot test; never used for training).

Inputs
  metadata/cmmd_tompei/images.csv, boxes.csv  (in this repository)
      4,162 CMMD images and the 1,770 official TOMPEI-CMMD v01 MLO polygons as boxes, with the breast-level BI-RADS,
      density and biopsy result. Built from the TOMPEI-CMMD clinical sheet and polygon JSONs (TCIA,
      doi:10.7937/WEZW-BH22). Views follow the file order of CMMD (1-1/1-3 CC, 1-2/1-4 MLO); ten breasts whose views
      a VinDr-trained view classifier found swapped were corrected.
  --dicom   the CMMD DICOMs (TCIA, doi:10.7937/tcia.eqde-4b16): the download folder or a zip of it. Files are found by
            their path from the "CMMD/" folder on, as listed in images.csv.

Outputs (data/external/cmmd_tompei/)
  global_224.npy (per image), tight_224, square_224, ctx2_224, self_rand_224 (per box) as uint8,
  images_meta.csv, boxes_meta.csv (with cache_index), config.json, and with --embed the frozen features
  emb_frozen_{encoder}/{array}.pt of the nine encoders (embed_frozen_backbones.run, as for VinDr).

The DICOM window (VOI LUT, 1st-99th percentile of the non-zero pixels) and crop_resize are those of the VinDr
research cache, so CMMD and VinDr crops are comparable.

  python scripts/research/build_cmmd_cache.py --dicom path/to/CMMD_download (or .zip) [--embed]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image
from pydicom.pixels import apply_voi_lut

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(Path(__file__).resolve().parent))
MANIFEST = ROOT / "metadata" / "cmmd_tompei"
OUT = ROOT / "data" / "external" / "cmmd_tompei"
BOX_ARRAYS = ("tight_224", "square_224", "ctx2_224", "self_rand_224")
ENCODERS = ("dinov2_s", "dinov2_s_reg", "dinov2_b", "dinov2_l", "dinov3_s", "dinov3_splus", "dinov3_b", "dinov3_l", "rad_dino")


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


class DicomSource:
    """CMMD DICOMs from the TCIA download folder or a zip of it, addressed by the path from "CMMD/" on."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.zip = zipfile.ZipFile(self.root) if self.root.suffix.lower() == ".zip" else None
        names = self.zip.namelist() if self.zip else [str(p) for p in self.root.rglob("*.dcm")]
        self.index = {}
        for n in names:
            m = n.replace("\\", "/")
            if "CMMD/" in m and m.lower().endswith(".dcm"):
                self.index[m[m.index("CMMD/"):]] = n

    def dataset(self, rel: str) -> pydicom.Dataset:
        n = self.index[rel]
        if self.zip:
            return pydicom.dcmread(io.BytesIO(self.zip.read(n)), force=True)
        return pydicom.dcmread(n, force=True)

    def image(self, rel: str) -> np.ndarray:
        return dicom_to_uint8(self.dataset(rel))


def dicom_to_uint8(ds: pydicom.Dataset) -> np.ndarray:
    try:
        image = apply_voi_lut(ds.pixel_array, ds)
    except Exception:
        image = ds.pixel_array
    image = image.astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        image = image.max() - image
    valid = image[image > 0]
    lo, hi = np.percentile(valid if valid.size else image, [1, 99])
    if hi <= lo:
        lo, hi = float(image.min()), float(image.max())
    image = (np.clip(image, lo, hi) - lo) / (hi - lo) if hi > lo else np.zeros_like(image, dtype=np.float32)
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def crop_resize(image: np.ndarray, x1: float, y1: float, x2: float, y2: float, size: int) -> np.ndarray:
    h, w = image.shape
    x1i = int(np.floor(max(0, min(w - 1, x1))))
    y1i = int(np.floor(max(0, min(h - 1, y1))))
    x2i = int(np.ceil(max(x1i + 1, min(w, x2))))
    y2i = int(np.ceil(max(y1i + 1, min(h, y2))))
    crop = Image.fromarray(image[y1i:y2i, x1i:x2i], mode="L").resize((size, size), Image.Resampling.BICUBIC)
    return np.asarray(crop, dtype=np.uint8)


def square_box(x1: float, y1: float, x2: float, y2: float, scale: float) -> tuple[float, float, float, float]:
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = scale * max(x2 - x1, y2 - y1) / 2
    return cx - half, cy - half, cx + half, cy + half


_src: DicomSource | None = None


def _init(root: str) -> None:
    global _src
    _src = DicomSource(Path(root))


def process_image(task):
    img_row, boxes = task
    img = _src.image(img_row["dicom_path"])
    h, w = img.shape
    out_img = np.asarray(Image.fromarray(img, mode="L").resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)
    small = img[::8, ::8] > 15
    ys, xs = np.where(small)
    out_boxes = []
    for b in boxes:
        x1, y1, x2, y2 = (float(b[k]) for k in ("x_min", "y_min", "x_max", "y_max"))
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        arr = {"tight_224": crop_resize(img, x1, y1, x2, y2, 224),
               "square_224": crop_resize(img, *square_box(x1, y1, x2, y2, 1.0), 224),
               "ctx2_224": crop_resize(img, *square_box(x1, y1, x2, y2, 2.0), 224)}
        # control crop: same size, random in-breast position not overlapping the box (seeded by the box id)
        rng = np.random.default_rng(zlib.crc32(b["box_id"].encode()))
        chosen, ok = (cx, cy), 0
        for _ in range(300):
            if not len(ys):
                break
            j = rng.integers(0, len(ys))
            px, py = xs[j] * 8 + 4, ys[j] * 8 + 4
            if abs(px - cx) > bw or abs(py - cy) > bh:
                chosen, ok = (px, py), 1
                break
        arr["self_rand_224"] = crop_resize(img, chosen[0] - bw / 2, chosen[1] - bh / 2, chosen[0] + bw / 2, chosen[1] + bh / 2, 224)
        out_boxes.append((b["box_id"], arr, {"self_rand_cx": chosen[0], "self_rand_cy": chosen[1], "self_rand_ok": ok}))
    return img_row["image_id"], out_img, {"img_h": h, "img_w": w}, out_boxes


def build(dicom: Path, workers: int, limit: int | None, out: Path) -> None:
    images = read_csv(MANIFEST / "images.csv")[:limit]
    keep = {r["image_id"] for r in images}
    boxes = [b for b in read_csv(MANIFEST / "boxes.csv") if b["image_id"] in keep]
    by_img = defaultdict(list)
    for b in boxes:
        by_img[b["image_id"]].append(b)
    img_index = {r["image_id"]: k for k, r in enumerate(images)}
    box_list = [b for r in images for b in by_img.get(r["image_id"], [])]
    box_index = {b["box_id"]: k for k, b in enumerate(box_list)}
    out.mkdir(parents=True, exist_ok=True)
    g = np.lib.format.open_memmap(out / "global_224.partial.npy", mode="w+", dtype=np.uint8, shape=(len(images), 224, 224))
    arrs = {k: np.lib.format.open_memmap(out / f"{k}.partial.npy", mode="w+", dtype=np.uint8, shape=(len(box_list), 224, 224))
            for k in BOX_ARRAYS}
    img_meta, box_meta = {}, {}
    tasks = [(r, by_img.get(r["image_id"], [])) for r in images]
    with Pool(workers, initializer=_init, initargs=(str(dicom),)) as pool:
        for n, (iid, gimg, meta, out_boxes) in enumerate(pool.imap_unordered(process_image, tasks, chunksize=4), 1):
            g[img_index[iid]] = gimg
            img_meta[iid] = meta
            for box_id, arr, info in out_boxes:
                for k, a in arr.items():
                    arrs[k][box_index[box_id]] = a
                box_meta[box_id] = info
            if n % 250 == 0:
                print(f"[cmmd] {n}/{len(tasks)} images", flush=True)
    g.flush()
    del g
    for k in list(arrs):
        arrs[k].flush()
    arrs.clear()  # release the memmaps before renaming (Windows)
    for k in ("global_224",) + BOX_ARRAYS:
        (out / f"{k}.partial.npy").replace(out / f"{k}.npy")
    write_csv(out / "images_meta.csv", [{"cache_index": img_index[r["image_id"]], **r, **img_meta[r["image_id"]]} for r in images])
    write_csv(out / "boxes_meta.csv", [{"cache_index": box_index[b["box_id"]], **b, **box_meta[b["box_id"]]} for b in box_list])
    (out / "config.json").write_text(json.dumps({"n_images": len(images), "n_boxes": len(box_list), "dicom": str(dicom)},
                                                indent=2), encoding="utf-8")
    print(f"[cmmd] done: {len(images)} images, {len(box_list)} boxes -> {out}", flush=True)


def embed(out: Path) -> None:
    from embed_frozen_backbones import run
    for name in ENCODERS:
        run(name, ["global_224", *BOX_ARRAYS], 224, 64, name == "dinov3_l", out)  # dinov3_l in fp32
        print(f"[cmmd] {name} features done", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dicom", type=Path, help="CMMD download folder or zip (needed unless --embed-only)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N images only")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--embed", action="store_true", help="also compute the frozen-encoder features (GPU)")
    ap.add_argument("--embed-only", action="store_true")
    a = ap.parse_args()
    if not a.embed_only:
        build(a.dicom, a.workers, a.limit, a.out)
    if a.embed or a.embed_only:
        embed(a.out)


if __name__ == "__main__":
    main()
