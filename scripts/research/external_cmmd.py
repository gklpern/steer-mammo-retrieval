"""CMMD external test set for finding-level retrieval (TOMPEI-CMMD official MLO polygons).

The crops and frozen-backbone embeddings were produced with the same DICOM window, crop and embedding
code as the VinDr research cache. `prepare()` copies what the retrieval project needs into
data/external/cmmd_tompei/ (read-only source: the TOMPEI-CMMD cache built from the CMMD zip and the
official TCIA annotations), so that the retrieval experiments do not depend on another project folder.

Label mapping to the four VinDr findings: mass -> Mass, calc -> Suspicious Calcification,
dist -> Architectural Distortion, FAD (focal asymmetric density) -> Focal Asymmetry.
Fibroadenoma (FA, a histological label) and lipoma are excluded.
"""
from __future__ import annotations

import csv
import hashlib
import os
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(os.environ.get("TOMPEI_CMMD_ROOT", ROOT.parent / "birads_reliability"))  # TOMPEI-CMMD preparation project
SRC_CACHE = SRC / "cache" / "tompei_official_v1"
SRC_ANN = SRC / "data" / "tompei_annotations"
OUT = ROOT / "data" / "external" / "cmmd_tompei"
LABEL_MAP = {"mass": "Mass", "calc": "Suspicious Calcification", "dist": "Architectural Distortion", "FAD": "Focal Asymmetry"}
ARRAYS = ("tight_224", "square_224", "ctx2_224", "global_224", "self_rand_224")
BACKBONES = ("dinov2_s", "dinov2_s_reg", "dinov2_b", "dinov2_l", "dinov3_s", "dinov3_splus", "dinov3_b", "dinov3_l", "rad_dino")


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    copied = {}
    for name in ("boxes_meta.csv", "images_meta.csv", "config.json") + tuple(f"{a}.npy" for a in ARRAYS):
        src, dst = SRC_CACHE / name, OUT / name
        if not dst.exists():
            shutil.copy2(src, dst)
        copied[name] = _md5(dst) if dst.suffix != ".npy" else dst.stat().st_size
    for b in BACKBONES:
        (OUT / f"emb_frozen_{b}").mkdir(exist_ok=True)
        for a in ARRAYS:
            src, dst = SRC_CACHE / f"emb_frozen_{b}" / f"{a}.pt", OUT / f"emb_frozen_{b}" / f"{a}.pt"
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
    ann = OUT / "annotations"
    ann.mkdir(exist_ok=True)
    for name in ("TOMPEI-CMMD_clinical_data_v01_20250121.xlsx",):
        if not (ann / name).exists():
            shutil.copy2(SRC_ANN / name, ann / name)
    breasts = SRC / "results" / "tables" / "tompei_official_breasts.csv"
    if not (ann / "tompei_official_breasts.csv").exists():
        shutil.copy2(breasts, ann / "tompei_official_breasts.csv")
    (OUT / "provenance.json").write_text(json.dumps({
        "source_cache": str(SRC_CACHE), "source_annotations": str(SRC_ANN),
        "note": "crops/embeddings built with the VinDr research-cache code (VOI LUT + 1-99 pct window, same crop_resize, "
                "embed_frozen_backbones.run); official TOMPEI-CMMD v01 MLO polygons (TCIA doi:10.7937/WEZW-BH22)",
        "label_map": LABEL_MAP, "files": copied}, indent=2), encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class CMMD:
    """Usable CMMD lesions (four findings) with metadata compatible with featlib.evaluate_sim."""

    def __init__(self) -> None:
        boxes = read_csv(OUT / "boxes_meta.csv")
        images = read_csv(OUT / "images_meta.csv")
        self.image_index = {r["image_id"]: int(r["cache_index"]) for r in images}
        self.images = images
        self.rows = [b for b in boxes if b["poly_type"].strip() in LABEL_MAP]
        self.box_index = [int(b["cache_index"]) for b in self.rows]
        self.metas = []
        for b in self.rows:
            self.metas.append({
                "bbox_id": f"cmmd:{b['box_id']}", "patient_id": f"cmmd:{b['patient_id']}", "study_id": f"cmmd:{b['patient_id']}",
                "image_id": f"cmmd:{b['image_id']}", "finding_categories": LABEL_MAP[b["poly_type"].strip()],
                "birads": b["birads"], "laterality": b["laterality"], "view": b["view"], "pathology": b["pathology"],
                "x_min": b["x_min"], "y_min": b["y_min"], "x_max": b["x_max"], "y_max": b["y_max"]})
        self.global_index = [self.image_index[b["image_id"]] for b in self.rows]

    def frozen(self, backbone: str, array: str) -> torch.Tensor:
        """[CLS; mean patch] features (each l2-normalised, then jointly) for the usable lesions."""
        p = torch.load(OUT / f"emb_frozen_{backbone}" / f"{array}.pt", weights_only=False)
        x = F.normalize(torch.cat([F.normalize(p["embeddings"].float(), dim=-1), F.normalize(p["patchmean"].float(), dim=-1)], 1), dim=-1)
        idx = self.global_index if array == "global_224" else self.box_index
        return x[idx]

    def array(self, name: str) -> np.ndarray:
        arr = np.load(OUT / f"{name}.npy", mmap_mode="r")
        idx = self.global_index if name == "global_224" else self.box_index
        return np.asarray(arr[idx])


if __name__ == "__main__":
    prepare()
    c = CMMD()
    from collections import Counter
    print(len(c.metas), Counter(m["finding_categories"] for m in c.metas))
    print(c.frozen("dinov2_s", "tight_224").shape, c.frozen("dinov2_s", "global_224").shape)
