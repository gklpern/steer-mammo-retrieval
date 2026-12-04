from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pydicom
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from pydicom.pixel_data_handlers.util import apply_voi_lut
from torch.utils.data import DataLoader, Dataset
from torch import nn
from torchvision import transforms
from torchvision import models as tv_models


NORMAL_LABEL = "No Finding"
SUPPORTED_ENCODERS = {
    "dinov2_vits14",
    "resnet50",
    "swin_t",
    "swin_v2_t",
    "convnext_tiny",
}
SUPPORTED_CROP_MODES = [
    "tight",
    "context_25",
    "pad_1_25",
    "pad_1_5",
    "pad_2_0",
    "square_tight",
    "square_1_25",
    "square_1_5",
    "square_2_0",
]


@dataclass
class LesionRecord:
    bbox_id: str
    image_id: str
    study_id: str
    patient_id: str
    split: str
    finding_categories: list[str]
    birads: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    image_width: int
    image_height: int


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    raw_root = (
        root
        / "data"
        / "raw"
        / "dataset"
        / "vindr-mammo-a-large-scale-benchmark-dataset-for-computer-aided-detection-and-diagnosis-in-full-field-digital-mammography-1.0.0"
    )
    audit_root = root / "results" / "dataset_audit" / "vindr_original_finding_audit"

    parser = argparse.ArgumentParser(description="Zero-shot ROI retrieval with DINOv2 embeddings.")
    parser.add_argument("--lesions-csv", type=Path, default=audit_root / "lesions.csv")
    parser.add_argument("--split-csv", type=Path, default=audit_root / "patient_split_v1.csv")
    parser.add_argument("--images-root", type=Path, default=raw_root / "images")
    parser.add_argument("--out-root", type=Path, default=root / "results" / "retrieval" / "zs_dinov2_roi")
    parser.add_argument("--encoder", choices=sorted(SUPPORTED_ENCODERS), default="dinov2_vits14")
    parser.add_argument("--crop-modes", nargs="+", choices=SUPPORTED_CROP_MODES, default=["tight", "context_25"])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit-per-split", type=int, default=None, help="Debug limit per split.")
    parser.add_argument("--visual-query-count", type=int, default=9)
    parser.add_argument("--force", action="store_true", help="Recompute embeddings even when files exist.")
    parser.add_argument("--skip-visuals", action="store_true")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_categories(raw: str) -> list[str]:
    raw = (raw or "").strip()
    if not raw:
        return []
    try:
        obj = ast.literal_eval(raw)
        if isinstance(obj, list):
            return [str(x).strip() for x in obj if str(x).strip()]
    except Exception:
        pass
    return [raw]


def is_abnormal(categories: list[str]) -> bool:
    return bool(categories) and any(c != NORMAL_LABEL for c in categories)


def safe_float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def load_records(lesions_csv: Path, split_csv: Path, limit_per_split: int | None) -> list[LesionRecord]:
    split_by_patient = {row["patient_id"]: row["split"] for row in read_csv(split_csv)}
    rows = read_csv(lesions_csv)
    records: list[LesionRecord] = []
    seen_by_split: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    for row in rows:
        categories = parse_categories(row.get("finding_category", ""))
        if not is_abnormal(categories):
            continue
        if not all((row.get(k) or "").strip() for k in ["x_min", "y_min", "x_max", "y_max"]):
            continue
        patient_id = row["patient_id"]
        split = split_by_patient.get(patient_id)
        if split not in {"train", "val", "test"}:
            continue
        if limit_per_split is not None and seen_by_split[split] >= limit_per_split:
            continue
        seen_by_split[split] += 1
        records.append(
            LesionRecord(
                bbox_id=row["lesion_id"],
                image_id=row["image_id"],
                study_id=row["exam_id"] or row["patient_id"],
                patient_id=patient_id,
                split=split,
                finding_categories=categories,
                birads=row.get("birads", ""),
                x_min=safe_float(row, "x_min"),
                y_min=safe_float(row, "y_min"),
                x_max=safe_float(row, "x_max"),
                y_max=safe_float(row, "y_max"),
                image_width=int(float(row["image_width"])),
                image_height=int(float(row["image_height"])),
            )
        )
    return records


def find_dicom(images_root: Path, study_id: str, image_id: str) -> Path:
    path = images_root / study_id / f"{image_id}.dicom"
    if path.exists():
        return path
    hits = list(images_root.glob(f"*/{image_id}.dicom"))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"DICOM not found for image_id={image_id}")


def read_dicom_uint8(path: Path) -> np.ndarray:
    ds = pydicom.dcmread(str(path))
    try:
        image = apply_voi_lut(ds.pixel_array, ds)
    except Exception:
        image = ds.pixel_array
    image = image.astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        image = image.max() - image
    valid = image[image > 0]
    if valid.size:
        lo, hi = np.percentile(valid, [1, 99])
    else:
        lo, hi = np.percentile(image, [1, 99])
    if hi <= lo:
        lo, hi = float(image.min()), float(image.max())
    if hi > lo:
        image = (np.clip(image, lo, hi) - lo) / (hi - lo)
    else:
        image = np.zeros_like(image, dtype=np.float32)
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def clip_box(
    record: LesionRecord,
    width: int,
    height: int,
    context_ratio: float,
    square: bool = False,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = record.x_min, record.y_min, record.x_max, record.y_max
    if square:
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        side = max(x2 - x1, y2 - y1)
        x1 = cx - side / 2.0
        x2 = cx + side / 2.0
        y1 = cy - side / 2.0
        y2 = cy + side / 2.0
    if context_ratio > 0:
        bw = x2 - x1
        bh = y2 - y1
        x1 -= bw * context_ratio
        x2 += bw * context_ratio
        y1 -= bh * context_ratio
        y2 += bh * context_ratio
    x1_i = int(math.floor(max(0, min(width - 1, x1))))
    y1_i = int(math.floor(max(0, min(height - 1, y1))))
    x2_i = int(math.ceil(max(x1_i + 1, min(width, x2))))
    y2_i = int(math.ceil(max(y1_i + 1, min(height, y2))))
    return x1_i, y1_i, x2_i, y2_i


def crop_mode_to_context(crop_mode: str) -> float:
    context, _square = crop_mode_to_params(crop_mode)
    return context


def crop_mode_to_params(crop_mode: str) -> tuple[float, bool]:
    mapping = {
        "tight": (0.0, False),
        "context_25": (0.25, False),
        "pad_1_25": (0.125, False),
        "pad_1_5": (0.25, False),
        "pad_2_0": (0.5, False),
        "square_tight": (0.0, True),
        "square_1_25": (0.125, True),
        "square_1_5": (0.25, True),
        "square_2_0": (0.5, True),
    }
    if crop_mode not in mapping:
        raise ValueError(f"Unsupported crop_mode={crop_mode}. Supported: {sorted(mapping)}")
    return mapping[crop_mode]


class ROILesionDataset(Dataset):
    def __init__(
        self,
        records: list[LesionRecord],
        images_root: Path,
        crop_mode: str,
        image_size: int,
        cache_root: Path | None = None,
    ):
        self.records = records
        self.images_root = images_root
        self.crop_mode = crop_mode
        self.cache_images_path: Path | None = None
        self.cache_index: dict[str, tuple[int, dict[str, str]]] = {}
        self._cached_images: np.ndarray | None = None
        if cache_root is not None:
            cache_dir = Path(cache_root) / f"{crop_mode}_{image_size}"
            self.cache_images_path = cache_dir / "images.npy"
            metadata_path = cache_dir / "metadata.csv"
            if not self.cache_images_path.exists() or not metadata_path.exists():
                raise FileNotFoundError(
                    f"Incomplete ROI cache at {cache_dir}; expected images.npy and metadata.csv."
                )
            cache_rows = read_csv(metadata_path)
            self.cache_index = {
                str(row["bbox_id"]): (int(row["cache_index"]), row)
                for row in cache_rows
            }
            missing = [record.bbox_id for record in records if record.bbox_id not in self.cache_index]
            if missing:
                raise KeyError(f"ROI cache is missing {len(missing)} requested bbox IDs; first={missing[0]}")
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, object]]:
        record = self.records[idx]
        if self.cache_images_path is not None:
            if self._cached_images is None:
                self._cached_images = np.load(self.cache_images_path, mmap_mode="r")
            cache_idx, cache_meta = self.cache_index[record.bbox_id]
            crop = np.asarray(self._cached_images[cache_idx], dtype=np.uint8)
            x1 = int(float(cache_meta["crop_x1"]))
            y1 = int(float(cache_meta["crop_y1"]))
            x2 = int(float(cache_meta["crop_x2"]))
            y2 = int(float(cache_meta["crop_y2"]))
        else:
            image = read_dicom_uint8(find_dicom(self.images_root, record.study_id, record.image_id))
            height, width = image.shape
            context_ratio, square = crop_mode_to_params(self.crop_mode)
            x1, y1, x2, y2 = clip_box(record, width, height, context_ratio, square=square)
            crop = image[y1:y2, x1:x2]
        pil = Image.fromarray(crop, mode="L").convert("RGB")
        meta = record_to_meta(record, self.crop_mode)
        meta.update({"crop_x1": x1, "crop_y1": y1, "crop_x2": x2, "crop_y2": y2})
        return self.transform(pil), meta


def collate_batch(batch: list[tuple[torch.Tensor, dict[str, object]]]) -> tuple[torch.Tensor, list[dict[str, object]]]:
    images = torch.stack([item[0] for item in batch], dim=0)
    metas = [item[1] for item in batch]
    return images, metas


def record_to_meta(record: LesionRecord, crop_mode: str) -> dict[str, object]:
    return {
        "bbox_id": record.bbox_id,
        "image_id": record.image_id,
        "study_id": record.study_id,
        "patient_id": record.patient_id,
        "split": record.split,
        "finding_categories": "|".join(record.finding_categories),
        "birads": record.birads,
        "crop_mode": crop_mode,
        "bbox_original_xmin": record.x_min,
        "bbox_original_ymin": record.y_min,
        "bbox_original_xmax": record.x_max,
        "bbox_original_ymax": record.y_max,
    }


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _load_torchvision_model(name: str) -> nn.Module:
    if name == "resnet50":
        model = tv_models.resnet50(weights=tv_models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Identity()
        return model
    if name == "swin_t":
        model = tv_models.swin_t(weights=tv_models.Swin_T_Weights.DEFAULT)
        model.head = nn.Identity()
        return model
    if name == "swin_v2_t":
        model = tv_models.swin_v2_t(weights=tv_models.Swin_V2_T_Weights.DEFAULT)
        model.head = nn.Identity()
        return model
    if name == "convnext_tiny":
        model = tv_models.convnext_tiny(weights=tv_models.ConvNeXt_Tiny_Weights.DEFAULT)
        model.classifier[-1] = nn.Identity()
        return model
    raise ValueError(f"Unsupported torchvision encoder: {name}")


def load_encoder(name: str, device: torch.device) -> torch.nn.Module:
    if name == "dinov2_vits14":
        hub_dir = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
        if hub_dir.exists():
            model = torch.hub.load(str(hub_dir), "dinov2_vits14", source="local")
        else:
            model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    elif name in SUPPORTED_ENCODERS:
        model = _load_torchvision_model(name)
    else:
        raise ValueError(f"Unsupported encoder={name}. Supported: {sorted(SUPPORTED_ENCODERS)}")
    model.eval().to(device)
    return model


@torch.inference_mode()
def infer_embedding_dim(model: torch.nn.Module, device: torch.device, image_size: int) -> int:
    was_training = model.training
    model.eval()
    dummy = torch.zeros((1, 3, image_size, image_size), device=device)
    output = model(dummy)
    if isinstance(output, dict):
        output = output.get("x_norm_clstoken", next(iter(output.values())))
    output = output.float().flatten(1)
    if was_training:
        model.train()
    return int(output.shape[1])


def split_records(records: list[LesionRecord], split: str) -> list[LesionRecord]:
    return [r for r in records if r.split == split]


def save_metadata_csv(path: Path, metas: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not metas:
        return
    fieldnames = list(metas[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metas)


@torch.inference_mode()
def extract_embeddings_for_split(
    model: torch.nn.Module,
    device: torch.device,
    records: list[LesionRecord],
    images_root: Path,
    crop_mode: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    out_pt: Path,
    out_csv: Path,
    force: bool,
) -> tuple[torch.Tensor, list[dict[str, object]]]:
    if out_pt.exists() and out_csv.exists() and not force:
        data = torch.load(out_pt, map_location="cpu", weights_only=False)
        return data["embeddings"], read_csv(out_csv)

    dataset = ROILesionDataset(records, images_root=images_root, crop_mode=crop_mode, image_size=image_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_batch,
        pin_memory=(device.type == "cuda"),
    )
    all_embeddings: list[torch.Tensor] = []
    all_metas: list[dict[str, object]] = []
    for images, metas in loader:
        images = images.to(device, non_blocking=True)
        output = model(images)
        if isinstance(output, dict):
            output = output.get("x_norm_clstoken", next(iter(output.values())))
        output = output.flatten(1)
        embeddings = F.normalize(output.float(), dim=-1).cpu()
        all_embeddings.append(embeddings)
        all_metas.extend(metas)
    embeddings_all = torch.cat(all_embeddings, dim=0) if all_embeddings else torch.empty((0, 0))
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"embeddings": embeddings_all, "metadata_csv": str(out_csv)}, out_pt)
    save_metadata_csv(out_csv, all_metas)
    return embeddings_all, all_metas


def labels(meta: dict[str, object]) -> set[str]:
    raw = str(meta.get("finding_categories", ""))
    return {x for x in raw.split("|") if x}


def exact_positive(q: dict[str, object], g: dict[str, object]) -> bool:
    return labels(q) == labels(g)


def shared_positive(q: dict[str, object], g: dict[str, object]) -> bool:
    return bool(labels(q) & labels(g))


def allowed_gallery(q: dict[str, object], g: dict[str, object]) -> bool:
    if q["bbox_id"] == g["bbox_id"]:
        return False
    if q["patient_id"] == g["patient_id"]:
        return False
    if q["study_id"] == g["study_id"]:
        return False
    if q["image_id"] == g["image_id"]:
        return False
    return True


def average_precision_at_k(hits: list[bool], k: int) -> float:
    score = 0.0
    hit_count = 0
    for rank, hit in enumerate(hits[:k], start=1):
        if hit:
            hit_count += 1
            score += hit_count / rank
    denom = min(sum(hits), k)
    return score / denom if denom > 0 else 0.0


def birads_label(meta: dict[str, object]) -> str:
    return str(meta.get("birads", "") or "").strip()


def birads_value(meta: dict[str, object]) -> float | None:
    raw = birads_label(meta).upper().replace("BI-RADS", "").replace("BIRADS", "").strip()
    raw = raw.replace("CATEGORY", "").strip()
    if not raw:
        return None
    for token in ["0", "1", "2", "3", "4", "5", "6"]:
        if raw.startswith(token):
            return float(token)
    return None


def evaluate_retrieval(
    embeddings: torch.Tensor,
    metas: list[dict[str, object]],
    positive_mode: str,
    out_dir: Path,
) -> dict[str, object]:
    pos_fn = shared_positive if positive_mode == "shared_finding" else exact_positive
    sim = embeddings @ embeddings.T
    n = len(metas)
    per_query: list[dict[str, object]] = []
    class_stats: dict[str, dict[str, float]] = {}

    valid_recalls = {1: [], 5: [], 10: []}
    valid_precisions = {1: [], 5: [], 10: []}
    ap10_values: list[float] = []
    birads_precisions = {1: [], 5: [], 10: []}
    birads_abs_diffs = {1: [], 5: [], 10: []}
    birads_top1_exact: list[float] = []
    no_positive = 0
    no_birads = 0

    for i in range(n):
        q = metas[i]
        eligible = [j for j in range(n) if allowed_gallery(q, metas[j])]
        positives = {j for j in eligible if pos_fn(q, metas[j])}
        if not positives:
            no_positive += 1
            per_query.append({"bbox_id": q["bbox_id"], "status": "no_positive_in_gallery"})
            continue
        ranked = sorted(eligible, key=lambda j: float(sim[i, j]), reverse=True)
        hits = [j in positives for j in ranked]
        q_birads = birads_label(q)
        q_birads_value = birads_value(q)
        has_birads = bool(q_birads)
        if has_birads and ranked:
            birads_top1_exact.append(float(birads_label(metas[ranked[0]]) == q_birads))
            for k in [1, 5, 10]:
                topk = ranked[:k]
                if topk:
                    birads_hits = [birads_label(metas[j]) == q_birads for j in topk if birads_label(metas[j])]
                    birads_precisions[k].append(float(sum(birads_hits) / k))
                    if q_birads_value is not None:
                        diffs = []
                        for j in topk:
                            g_value = birads_value(metas[j])
                            if g_value is not None:
                                diffs.append(abs(q_birads_value - g_value))
                        if diffs:
                            birads_abs_diffs[k].append(float(np.mean(diffs)))
        else:
            no_birads += 1
        row = {
            "bbox_id": q["bbox_id"],
            "status": "ok",
            "eligible_gallery": len(eligible),
            "eligible_positives": len(positives),
            "recall_at_1": float(any(hits[:1])),
            "recall_at_5": float(any(hits[:5])),
            "recall_at_10": float(any(hits[:10])),
            "precision_at_1": float(sum(hits[:1]) / 1),
            "precision_at_5": float(sum(hits[:5]) / 5),
            "precision_at_10": float(sum(hits[:10]) / 10),
            "ap_at_10": average_precision_at_k(hits, 10),
            "birads_top1_exact": "" if not has_birads or not ranked else float(birads_label(metas[ranked[0]]) == q_birads),
            "birads_precision_at_5": ""
            if not has_birads or not ranked
            else float(sum(birads_label(metas[j]) == q_birads for j in ranked[:5]) / 5),
            "birads_precision_at_10": ""
            if not has_birads or not ranked
            else float(sum(birads_label(metas[j]) == q_birads for j in ranked[:10]) / 10),
            "top10_birads": "|".join(birads_label(metas[j]) for j in ranked[:10]),
            "top5_bbox_ids": "|".join(str(metas[j]["bbox_id"]) for j in ranked[:5]),
            "top5_hits": "|".join("1" if h else "0" for h in hits[:5]),
            "top5_scores": "|".join(f"{float(sim[i, j]):.6f}" for j in ranked[:5]),
        }
        per_query.append(row)
        for k in valid_recalls:
            valid_recalls[k].append(float(row[f"recall_at_{k}"]))
            valid_precisions[k].append(float(row[f"precision_at_{k}"]))
        ap10_values.append(float(row["ap_at_10"]))
        for cls in labels(q):
            stats = class_stats.setdefault(cls, {"query_count": 0, "recall5_sum": 0, "positive_sum": 0})
            stats["query_count"] += 1
            stats["recall5_sum"] += float(row["recall_at_5"])
            stats["positive_sum"] += len(positives)

    per_class = []
    for cls, stats in sorted(class_stats.items()):
        qc = stats["query_count"]
        per_class.append(
            {
                "finding_category": cls,
                "query_count": int(qc),
                "recall_at_5": stats["recall5_sum"] / qc if qc else 0.0,
                "avg_eligible_gallery_positives": stats["positive_sum"] / qc if qc else 0.0,
            }
        )
    macro_recall5 = float(np.mean([row["recall_at_5"] for row in per_class])) if per_class else 0.0
    metrics = {
        "positive_mode": positive_mode,
        "query_count": n,
        "evaluated_query_count": len(ap10_values),
        "no_positive_in_gallery": no_positive,
        "recall_at_1": float(np.mean(valid_recalls[1])) if valid_recalls[1] else 0.0,
        "recall_at_5": float(np.mean(valid_recalls[5])) if valid_recalls[5] else 0.0,
        "recall_at_10": float(np.mean(valid_recalls[10])) if valid_recalls[10] else 0.0,
        "precision_at_1": float(np.mean(valid_precisions[1])) if valid_precisions[1] else 0.0,
        "precision_at_5": float(np.mean(valid_precisions[5])) if valid_precisions[5] else 0.0,
        "precision_at_10": float(np.mean(valid_precisions[10])) if valid_precisions[10] else 0.0,
        "map_at_10": float(np.mean(ap10_values)) if ap10_values else 0.0,
        "macro_recall_at_5": macro_recall5,
        "birads_query_count": len(birads_top1_exact),
        "no_birads_query_count": no_birads,
        "birads_top1_exact": float(np.mean(birads_top1_exact)) if birads_top1_exact else 0.0,
        "birads_precision_at_1": float(np.mean(birads_precisions[1])) if birads_precisions[1] else 0.0,
        "birads_precision_at_5": float(np.mean(birads_precisions[5])) if birads_precisions[5] else 0.0,
        "birads_precision_at_10": float(np.mean(birads_precisions[10])) if birads_precisions[10] else 0.0,
        "birads_mean_abs_diff_at_1": float(np.mean(birads_abs_diffs[1])) if birads_abs_diffs[1] else 0.0,
        "birads_mean_abs_diff_at_5": float(np.mean(birads_abs_diffs[5])) if birads_abs_diffs[5] else 0.0,
        "birads_mean_abs_diff_at_10": float(np.mean(birads_abs_diffs[10])) if birads_abs_diffs[10] else 0.0,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_dict_rows(out_dir / f"per_query_{positive_mode}.csv", per_query)
    write_dict_rows(out_dir / f"per_class_{positive_mode}.csv", per_class)
    (out_dir / f"metrics_{positive_mode}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def write_dict_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mask_id(value: object) -> str:
    return hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:8]


def render_roi(record_meta: dict[str, object], images_root: Path, size: int = 224) -> Image.Image:
    record = LesionRecord(
        bbox_id=str(record_meta["bbox_id"]),
        image_id=str(record_meta["image_id"]),
        study_id=str(record_meta["study_id"]),
        patient_id=str(record_meta["patient_id"]),
        split=str(record_meta["split"]),
        finding_categories=str(record_meta["finding_categories"]).split("|"),
        birads=str(record_meta.get("birads", "")),
        x_min=float(record_meta["bbox_original_xmin"]),
        y_min=float(record_meta["bbox_original_ymin"]),
        x_max=float(record_meta["bbox_original_xmax"]),
        y_max=float(record_meta["bbox_original_ymax"]),
        image_width=0,
        image_height=0,
    )
    image = read_dicom_uint8(find_dicom(images_root, record.study_id, record.image_id))
    h, w = image.shape
    context_ratio, square = crop_mode_to_params(str(record_meta["crop_mode"]))
    x1, y1, x2, y2 = clip_box(record, w, h, context_ratio, square=square)
    crop = Image.fromarray(image[y1:y2, x1:x2], mode="L").convert("RGB")
    crop.thumbnail((size, size), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), "black")
    canvas.paste(crop, ((size - crop.width) // 2, (size - crop.height) // 2))
    return canvas


def retrieval_visuals(
    embeddings: torch.Tensor,
    metas: list[dict[str, object]],
    images_root: Path,
    out_dir: Path,
    query_count: int,
) -> None:
    if query_count <= 0 or len(metas) < 2:
        return
    sim = embeddings @ embeddings.T
    candidates = []
    for i, q in enumerate(metas):
        eligible = [j for j in range(len(metas)) if allowed_gallery(q, metas[j])]
        positives = {j for j in eligible if shared_positive(q, metas[j])}
        if not positives:
            continue
        ranked = sorted(eligible, key=lambda j: float(sim[i, j]), reverse=True)[:5]
        hits = [j in positives for j in ranked]
        hit_count = sum(hits)
        bucket = "success" if hit_count >= 3 else "partial" if hit_count >= 1 else "failure"
        candidates.append((bucket, i, ranked, hits))

    selected = []
    for bucket in ["success", "partial", "failure"]:
        selected.extend([x for x in candidates if x[0] == bucket][: max(1, query_count // 3)])
    selected = selected[:query_count]
    if not selected:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    tile_w, tile_h = 224, 285
    for page_idx, (bucket, qi, ranked, hits) in enumerate(selected, start=1):
        canvas = Image.new("RGB", (tile_w * 6, tile_h), "white")
        draw = ImageDraw.Draw(canvas)
        items = [qi] + ranked
        labels = ["QUERY"] + [f"TOP-{i}" for i in range(1, 6)]
        for col, idx in enumerate(items):
            meta = metas[idx]
            img = render_roi(meta, images_root, size=224)
            x0 = col * tile_w
            canvas.paste(img, (x0, 0))
            hit_text = "" if col == 0 else ("hit" if hits[col - 1] else "miss")
            score_text = "" if col == 0 else f"sim {float(sim[qi, idx]):.3f}"
            lines = [
                labels[col],
                score_text or bucket,
                str(meta["finding_categories"])[:32],
                str(meta.get("birads", "")),
                f"p:{mask_id(meta['patient_id'])} s:{mask_id(meta['study_id'])}",
                hit_text,
            ]
            draw.text((x0 + 4, 228), "\n".join(lines), fill="black")
        canvas.save(out_dir / f"retrieval_top5_{page_idx:02d}_{bucket}.png")


def run_experiment(args: argparse.Namespace, crop_mode: str, records: list[LesionRecord], model: torch.nn.Module, device: torch.device) -> dict[str, object]:
    exp_dir = args.out_root / crop_mode
    split_data: dict[str, tuple[torch.Tensor, list[dict[str, object]]]] = {}
    for split in ["train", "val", "test"]:
        split_recs = split_records(records, split)
        embeddings, metas = extract_embeddings_for_split(
            model=model,
            device=device,
            records=split_recs,
            images_root=args.images_root,
            crop_mode=crop_mode,
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            out_pt=exp_dir / f"embeddings_{split}.pt",
            out_csv=exp_dir / f"metadata_{split}.csv",
            force=args.force,
        )
        split_data[split] = (embeddings, metas)

    test_embeddings, test_metas = split_data["test"]
    metrics_shared = evaluate_retrieval(test_embeddings, test_metas, "shared_finding", exp_dir)
    metrics_exact = evaluate_retrieval(test_embeddings, test_metas, "exact_label", exp_dir)
    if not args.skip_visuals:
        retrieval_visuals(
            embeddings=test_embeddings,
            metas=test_metas,
            images_root=args.images_root,
            out_dir=exp_dir / "retrieval_examples",
            query_count=args.visual_query_count,
        )
    return {"crop_mode": crop_mode, "shared_finding": metrics_shared, "exact_label": metrics_exact}


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    records = load_records(args.lesions_csv, args.split_csv, args.limit_per_split)
    if not records:
        raise RuntimeError("No lesion records found.")
    model = load_encoder(args.encoder, device)
    summaries = []
    for crop_mode in args.crop_modes:
        summaries.append(run_experiment(args, crop_mode, records, model, device))
    (args.out_root / "experiment_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    write_comparison_table(args.out_root, summaries)
    print(json.dumps(summaries, indent=2))


def write_comparison_table(out_root: Path, summaries: list[dict[str, object]]) -> None:
    rows = []
    for summary in summaries:
        crop = summary["crop_mode"]
        for mode in ["shared_finding", "exact_label"]:
            metrics = summary[mode]
            assert isinstance(metrics, dict)
            row = {"crop_mode": crop, "positive_mode": mode}
            row.update(metrics)
            rows.append(row)
    write_dict_rows(out_root / "tight_vs_context_metrics.csv", rows)


if __name__ == "__main__":
    main()
