"""Shared feature-level utilities for the 2026-09 research loop.

All experiments in ``scripts/research`` operate on cached, frozen embeddings so that a
head-level hypothesis can be tested in seconds. The evaluator here is a vectorised
re-implementation of ``scripts/eval/evaluate_lesion_retrieval_complete.py`` and is checked
against it by ``verify_featlib.py``.
"""
from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
CLEAN_ROOT = ROOT / "results" / "paper_clean_lesion4"
RESEARCH_ROOT = ROOT / "results" / "research_2026_09"
LABELS4 = ["Mass", "Suspicious Calcification", "Focal Asymmetry", "Architectural Distortion"]
SEEDS = (42, 123, 2026)
RANKS = (1, 5, 10)
META_CSV = ROOT / "data" / "metadata" / "metadata.csv"
BREAST_CSV = ROOT / "data" / "metadata" / "breast-level_annotations.csv"
NEG_CSV = ROOT / "results" / "detection" / "yolo26m_vindr_chinese" / "full_no_finding_conf045_official_test_split.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def label_set(meta: dict[str, object]) -> set[str]:
    return {x for x in str(meta.get("finding_categories", "")).split("|") if x}


# --------------------------------------------------------------------------------------
# Feature loading
# --------------------------------------------------------------------------------------


@dataclass
class Split:
    name: str
    metas: list[dict[str, object]]
    feats: dict[str, torch.Tensor] = field(default_factory=dict)

    @property
    def targets(self) -> torch.Tensor:
        y = torch.zeros(len(self.metas), len(LABELS4))
        for i, meta in enumerate(self.metas):
            for label in label_set(meta):
                if label in LABELS4:
                    y[i, LABELS4.index(label)] = 1.0
        return y

    def subset(self, idx: list[int] | torch.Tensor) -> "Split":
        idx_list = [int(i) for i in idx]
        return Split(self.name, [self.metas[i] for i in idx_list], {k: v[idx_list] for k, v in self.feats.items()})


def _load_pt(path: Path) -> torch.Tensor:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    emb = payload["embeddings"] if isinstance(payload, dict) else payload
    return emb.float()


def load_cache_split(seed: int, split: str, kinds: tuple[str, ...] = ("local", "global")) -> Split:
    """Load cached encoder features of the lesion-4 encoder for one seed and split.

    kinds: local (tight), context_25, pad_2_0, global, paired_global
    """
    cache = CLEAN_ROOT / "fusion" / f"seed_{seed}" / "embedding_cache"
    name_map = {
        "local": "local",
        "context_25": "local_context_25",
        "pad_2_0": "local_pad_2_0",
        "global": "global",
        "paired_global": "paired_global",
    }
    ref_metas = [dict(row) for row in read_csv(cache / f"{split}_local.csv")]
    order = {m["bbox_id"]: i for i, m in enumerate(ref_metas)}
    out = Split(split, ref_metas)
    for kind in kinds:
        stem = f"{split}_{name_map[kind]}"
        emb = _load_pt(cache / f"{stem}.pt")
        metas = read_csv(cache / f"{stem}.csv")
        if len(metas) != emb.shape[0]:
            raise ValueError(f"row mismatch in {stem}")
        aligned = torch.zeros(len(ref_metas), emb.shape[1])
        seen = 0
        for row_idx, meta in enumerate(metas):
            if meta["bbox_id"] in order:
                aligned[order[meta["bbox_id"]]] = emb[row_idx]
                seen += 1
        if seen != len(ref_metas):
            raise ValueError(f"{stem}: aligned {seen} of {len(ref_metas)}")
        out.feats[kind] = F.normalize(aligned, dim=-1)
    return out


def load_seed(seed: int, kinds: tuple[str, ...] = ("local", "global")) -> dict[str, Split]:
    return {s: load_cache_split(seed, s, kinds) for s in ("train", "val", "test")}


_IMAGE_META: dict[str, dict[str, str]] | None = None


def image_metadata() -> dict[str, dict[str, str]]:
    """image_id -> acquisition + breast metadata (vendor, model, age, density, view, laterality)."""
    global _IMAGE_META
    if _IMAGE_META is not None:
        return _IMAGE_META
    out: dict[str, dict[str, str]] = {}
    with META_CSV.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        idx = {name: i for i, name in enumerate(header)}
        for row in reader:
            image_id = row[0]
            age_raw = row[idx["Patient's Age"]].rstrip("Y").lstrip("0")
            out[image_id] = {
                "vendor": row[idx["Manufacturer"]].strip().upper(),
                "vendor_model": row[idx["Manufacturer's Model Name"]].strip(),
                "age": age_raw if age_raw else "",
                "pixel_spacing": row[idx["Imager Pixel Spacing"]],
            }
    for row in read_csv(BREAST_CSV):
        entry = out.setdefault(row["image_id"], {})
        entry.update(
            {
                "density": row["breast_density"],
                "view": row["view_position"],
                "laterality": row["laterality"],
                "breast_birads": row["breast_birads"],
                "study_id": row["study_id"],
                "height": row["height"],
                "width": row["width"],
            }
        )
    _IMAGE_META = out
    return out


def enrich(metas: list[dict[str, object]]) -> None:
    info = image_metadata()
    for meta in metas:
        extra = info.get(str(meta["image_id"]), {})
        for key in ("vendor", "vendor_model", "age", "density", "view", "laterality"):
            meta.setdefault(key, extra.get(key, ""))
        try:
            x1 = float(meta["bbox_original_xmin"]); x2 = float(meta["bbox_original_xmax"])
            y1 = float(meta["bbox_original_ymin"]); y2 = float(meta["bbox_original_ymax"])
            w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
            meta["bbox_long_px"] = max(w, h)
            meta["bbox_aspect"] = max(w, h) / min(w, h)
        except (KeyError, ValueError):
            pass


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------


def _ids(metas: list[dict[str, object]], key: str) -> torch.Tensor:
    lookup: dict[str, int] = {}
    return torch.tensor([lookup.setdefault(str(m.get(key, "")), len(lookup)) for m in metas])


def eligibility(query_metas: list[dict[str, object]], gallery_metas: list[dict[str, object]]) -> torch.Tensor:
    """Eligible gallery mask: different bbox, patient, study, and image."""
    both = query_metas + gallery_metas
    nq = len(query_metas)
    mask = torch.ones(nq, len(gallery_metas), dtype=torch.bool)
    for key in ("bbox_id", "patient_id", "study_id", "image_id"):
        ids = _ids(both, key)
        mask &= ids[:nq, None] != ids[None, nq:]
    return mask


def label_matrix(metas: list[dict[str, object]], labels: list[str] = LABELS4) -> torch.Tensor:
    y = torch.zeros(len(metas), len(labels))
    for i, meta in enumerate(metas):
        for label in label_set(meta):
            if label in labels:
                y[i, labels.index(label)] = 1.0
    return y


def birads_num(meta: dict[str, object]) -> float:
    raw = str(meta.get("birads", "") or "").upper().replace("BI-RADS", "").strip()
    for token in "0123456":
        if raw.startswith(token):
            return float(token)
    return float("nan")


@dataclass
class EvalResult:
    metrics: dict[str, float]
    per_query: dict[str, np.ndarray]  # metric -> per-query array (NaN where not evaluable)
    per_class: dict[str, dict[str, float]]
    ranked: torch.Tensor  # top-10 gallery indices per query


def evaluate_sim(
    sim: torch.Tensor,
    query_metas: list[dict[str, object]],
    gallery_metas: list[dict[str, object]] | None = None,
    positive_mode: str = "shared_finding",
    gallery_negative_mask: torch.Tensor | None = None,
    eligible: torch.Tensor | None = None,
) -> EvalResult:
    """Vectorised retrieval evaluation. Same definitions as evaluate_lesion_retrieval_complete.

    If gallery_metas is None the query set is also the gallery (clean protocol). Gallery items
    with no finding labels (Detector Negatives) are never positives; their share of the top-k is
    reported as contamination.
    """
    if gallery_metas is None:
        gallery_metas = query_metas
    sim = sim.float().cpu()
    if eligible is None:
        eligible = eligibility(query_metas, gallery_metas)
    yq = label_matrix(query_metas)
    yg = label_matrix(gallery_metas)
    if positive_mode == "shared_finding":
        positive = (yq @ yg.T) > 0
    else:
        positive = (yq[:, None, :] == yg[None, :, :]).all(-1) & (yg.sum(1) > 0)[None, :]
    positive &= eligible
    masked = sim.masked_fill(~eligible, float("-inf"))
    order = torch.sort(masked, dim=1, descending=True, stable=True).indices
    hits = torch.gather(positive, 1, order)
    n_pos = positive.sum(1)
    valid = n_pos > 0
    out: dict[str, np.ndarray] = {}
    for k in RANKS:
        out[f"recall_at_{k}"] = hits[:, :k].any(1).float().numpy()
        out[f"precision_at_{k}"] = (hits[:, :k].float().sum(1) / k).numpy()
    h10 = hits[:, :10].float()
    cum = h10.cumsum(1)
    ranks = torch.arange(1, 11).float()
    ap = (h10 * cum / ranks).sum(1) / n_pos.clamp(max=10).clamp(min=1).float()
    out["ap_at_10"] = ap.numpy()
    if gallery_negative_mask is not None:
        neg_sorted = torch.gather(gallery_negative_mask[None, :].expand_as(order), 1, order)
        out["neg_top1"] = neg_sorted[:, 0].float().numpy()
        out["neg_frac_at_5"] = neg_sorted[:, :5].float().mean(1).numpy()
        out["clean_at_5"] = (~neg_sorted[:, :5].any(1)).float().numpy()
    # BI-RADS agreement (label string match, as in the reference evaluator)
    qb = [str(m.get("birads", "") or "").strip() for m in query_metas]
    gb = [str(m.get("birads", "") or "").strip() for m in gallery_metas]
    top = order[:, :5].numpy()
    b_top1 = np.array([float(gb[top[i, 0]] == qb[i]) if qb[i] else np.nan for i in range(len(qb))])
    b_p5 = np.array([np.mean([gb[j] == qb[i] for j in top[i]]) if qb[i] else np.nan for i in range(len(qb))])
    out["birads_top1"] = b_top1
    out["birads_p5"] = b_p5
    vmask = valid.numpy()
    for key in out:
        out[key] = np.where(vmask, out[key], np.nan)
    metrics = {"n_queries": float(len(query_metas)), "n_evaluated": float(vmask.sum())}
    for key, arr in out.items():
        name = "map_at_10" if key == "ap_at_10" else key
        metrics[name] = float(np.nanmean(arr)) if np.isfinite(arr).any() else 0.0
    per_class: dict[str, dict[str, float]] = {}
    for c, label in enumerate(LABELS4):
        rows = (yq[:, c] > 0).numpy() & vmask
        if rows.sum() == 0:
            continue
        per_class[label] = {"n": float(rows.sum())}
        for key, arr in out.items():
            name = "map_at_10" if key == "ap_at_10" else key
            per_class[label][name] = float(np.nanmean(arr[rows]))
    for key in list(out):
        name = "map_at_10" if key == "ap_at_10" else key
        vals = [pc[name] for pc in per_class.values()]
        metrics[f"macro_{name}"] = float(np.mean(vals)) if vals else 0.0
    return EvalResult(metrics, out, per_class, order[:, :10])


def evaluate_emb(emb: torch.Tensor, metas: list[dict[str, object]], positive_mode: str = "shared_finding") -> EvalResult:
    emb = F.normalize(emb.float(), dim=-1)
    return evaluate_sim(emb @ emb.T, metas, positive_mode=positive_mode)


def selection_score(res: EvalResult) -> float:
    return 0.5 * res.metrics["map_at_10"] + 0.5 * res.metrics["macro_map_at_10"]


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------


def cluster_bootstrap_delta(
    a: np.ndarray,
    b: np.ndarray,
    clusters: list[str],
    iters: int = 10000,
    seed: int = 2026,
) -> dict[str, float]:
    """Paired patient-cluster bootstrap of mean(b - a). Returns delta, 95% CI and two-sided p."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    diff = (b - a)[keep]
    cl = np.asarray(clusters)[keep]
    uniq, inv = np.unique(cl, return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(iters, len(uniq)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    delta = float(diff.mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2.0 * min((boot <= 0).mean(), (boot >= 0).mean())
    return {"delta": delta, "ci_low": float(lo), "ci_high": float(hi), "p": float(min(1.0, max(p, 1.0 / iters)))}


def macro_bootstrap_delta(
    a: np.ndarray,
    b: np.ndarray,
    metas: list[dict[str, object]],
    iters: int = 5000,
    seed: int = 2026,
) -> dict[str, float]:
    """Patient-cluster bootstrap for the macro (class-mean) difference."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    y = label_matrix(metas).numpy() > 0
    patients = np.array([str(m["patient_id"]) for m in metas])
    uniq, inv = np.unique(patients, return_inverse=True)
    groups = [np.where(inv == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)

    def macro(values: np.ndarray, idx: np.ndarray) -> float:
        vals = []
        for c in range(y.shape[1]):
            rows = idx[y[idx, c] & np.isfinite(values[idx])]
            if len(rows):
                vals.append(values[rows].mean())
        return float(np.mean(vals))

    all_idx = np.arange(len(metas))
    delta = macro(b, all_idx) - macro(a, all_idx)
    boots = np.empty(iters)
    for it in range(iters):
        pick = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[g] for g in pick])
        boots[it] = macro(b, idx) - macro(a, idx)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2.0 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"delta": float(delta), "ci_low": float(lo), "ci_high": float(hi), "p": float(min(1.0, max(p, 1.0 / iters)))}


def fmt(metrics: dict[str, float], keys: tuple[str, ...] = ("recall_at_1", "recall_at_5", "precision_at_5", "map_at_10", "macro_map_at_10")) -> str:
    return " ".join(f"{k.replace('_at_', '@').replace('recall', 'R').replace('precision', 'P')}={metrics[k]:.4f}" for k in keys)
