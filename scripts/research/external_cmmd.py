"""CMMD external test set for finding-level retrieval (TOMPEI-CMMD official MLO polygons).

The crops and frozen-encoder features are built by build_cmmd_cache.py into data/external/cmmd_tompei/ with the same
DICOM window, crop and embedding code as the VinDr research cache. CMMD is used only for testing.

Label mapping to the four VinDr findings: mass -> Mass, calc -> Suspicious Calcification,
dist -> Architectural Distortion, FAD (focal asymmetric density) -> Focal Asymmetry.
Fibroadenoma (FA, a histological label) and lipoma are excluded.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "external" / "cmmd_tompei"
LABEL_MAP = {"mass": "Mass", "calc": "Suspicious Calcification", "dist": "Architectural Distortion", "FAD": "Focal Asymmetry"}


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
    c = CMMD()
    from collections import Counter
    print(len(c.metas), Counter(m["finding_categories"] for m in c.metas))
    print(c.frozen("dinov2_s", "tight_224").shape, c.frozen("dinov2_s", "global_224").shape)
