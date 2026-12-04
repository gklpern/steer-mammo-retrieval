"""Add full mammograms (downscaled, lesion box as normalised coordinates) to the static demo.

    .venv\\Scripts\\python.exe scripts\\research\\single\\demo_static_full.py

Writes results/research_2026_09/single/demo_static/full/<set>_<k>.jpg (one file per mammogram) and full.js
(per lesion: file and box). Same window as the paper's crops (VOI LUT, 1-99 percentile). VinDr DICOMs come from
data/raw; CMMD DICOMs are read (read-only) from the TOMPEI-CMMD zip of the birads_reliability project.
Local use only (dataset licences).
"""
from __future__ import annotations

import io
import os
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image
from pydicom.pixels import apply_voi_lut

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (HERE, HERE.parent, ROOT / "scripts" / "eval", ROOT / "scripts" / "train"):
    sys.path.append(str(p))
from ftlib import OUT_ROOT  # noqa: E402

from build_research_cache import IMAGES_ROOT  # noqa: E402
from external_cmmd import CMMD  # noqa: E402
from task3 import L3, Task3  # noqa: E402
from zero_shot_roi_retrieval import find_dicom, read_dicom_uint8  # noqa: E402

OUT = OUT_ROOT / "demo_static"
CMMD_ZIP = Path(os.environ.get("TOMPEI_CMMD_ZIP", ROOT.parent / "birads_reliability" / "tompei_cmmd_dataset.zip"))
CMMD_META = ROOT / "data" / "external" / "cmmd_tompei" / "images_meta.csv"
LONG = 640


def window(ds: pydicom.Dataset) -> np.ndarray:
    try:
        a = apply_voi_lut(ds.pixel_array, ds)
    except Exception:
        a = ds.pixel_array
    a = a.astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        a = a.max() - a
    v = a[a > 0]
    lo, hi = np.percentile(v, [1, 99]) if v.size else (a.min(), a.max())
    return (np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def save(a: np.ndarray, path: Path) -> tuple[int, int]:
    h, w = a.shape[:2]
    s = LONG / max(h, w)
    Image.fromarray(a).resize((round(w * s), round(h * s)), Image.BILINEAR).save(path, quality=85)
    return h, w


def main() -> None:
    (OUT / "full").mkdir(parents=True, exist_ok=True)
    full: dict[str, list] = {"test": [], "cmmd": []}

    t = Task3()
    files: dict[str, tuple[int, int, int]] = {}
    for m in t.metas["test"]:
        iid = str(m["image_id"])
        if iid not in files:
            a = read_dicom_uint8(find_dicom(IMAGES_ROOT, str(m["study_id"]), iid))
            k = len(files)
            files[iid] = (k, *save(a, OUT / "full" / f"test_{k}.jpg"))
        k, h, w = files[iid]
        box = [float(m["x_min"]) / w, float(m["y_min"]) / h, float(m["x_max"]) / w, float(m["y_max"]) / h]
        full["test"].append([f"full/test_{k}.jpg", [round(x, 4) for x in box]])
    print("test", len(full["test"]), "lesions,", len(files), "images")

    import csv
    with open(CMMD_META, newline="", encoding="utf-8") as f:
        member = {r["image_id"]: r["zip_member"] for r in csv.DictReader(f)}
    cm = CMMD()
    keep = [i for i, m in enumerate(cm.metas) if m["finding_categories"] in L3]
    files = {}
    with zipfile.ZipFile(CMMD_ZIP) as z:
        for n, i in enumerate(keep):
            m = cm.metas[i]
            iid = str(m["image_id"]).removeprefix("cmmd:")
            if iid not in files:
                ds = pydicom.dcmread(io.BytesIO(z.read(member[iid])))
                k = len(files)
                files[iid] = (k, *save(window(ds), OUT / "full" / f"cmmd_{k}.jpg"))
            k, h, w = files[iid]
            box = [float(m["x_min"]) / w, float(m["y_min"]) / h, float(m["x_max"]) / w, float(m["y_max"]) / h]
            full["cmmd"].append([f"full/cmmd_{k}.jpg", [round(x, 4) for x in box]])
            if n % 200 == 0:
                print("cmmd", n, flush=True)
    print("cmmd", len(full["cmmd"]), "lesions,", len(files), "images")
    (OUT / "full.js").write_text("window.FULL = " + json.dumps(full) + ";\n", encoding="utf-8")
    print("written", OUT / "full.js")


if __name__ == "__main__":
    main()
