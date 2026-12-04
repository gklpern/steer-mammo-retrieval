"""Loader for the research image cache embeddings (lesions + Detector Negatives)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from featlib import ROOT, label_matrix, read_csv

CACHE = ROOT / "data" / "cache" / "research_2026_09"


@dataclass
class RSplit:
    metas: list[dict[str, object]]
    feats: dict[str, torch.Tensor]
    logits: dict[str, torch.Tensor]

    @property
    def targets(self) -> torch.Tensor:
        return label_matrix(self.metas)

    def select(self, idx: list[int]) -> "RSplit":
        return RSplit([self.metas[i] for i in idx], {k: v[idx] for k, v in self.feats.items()}, {k: v[idx] for k, v in self.logits.items()})


def load_records() -> list[dict[str, object]]:
    rows = [dict(r) for r in read_csv(CACHE / "records.csv")]
    for r in rows:
        r["bbox_id"] = r["key"]
        r["bbox_original_xmin"], r["bbox_original_ymin"] = r["x_min"], r["y_min"]
        r["bbox_original_xmax"], r["bbox_original_ymax"] = r["x_max"], r["y_max"]
    return rows


def load_research(seed: int, arrays: tuple[str, ...] = ("tight_224", "global_224"), prefix: str = "emb_lesion4_seed") -> dict[str, dict[str, RSplit]]:
    """Returns {split: {"lesion": RSplit, "dn": RSplit}}."""
    records = load_records()
    feats, logits = {}, {}
    for name in arrays:
        payload = torch.load(CACHE / f"{prefix}{seed}" / f"{name}.pt", weights_only=False)
        feats[name] = F.normalize(payload["embeddings"].float(), dim=-1)
        if "logits" in payload:
            logits[name] = payload["logits"].float()
    out: dict[str, dict[str, RSplit]] = {}
    for split in ("train", "val", "test"):
        out[split] = {}
        for kind, tag in (("lesion", "lesion"), ("dn", "detector_negative")):
            idx = [i for i, r in enumerate(records) if r["split"] == split and r["kind"] == tag]
            out[split][kind] = RSplit([records[i] for i in idx], {k: v[idx] for k, v in feats.items()}, {k: v[idx] for k, v in logits.items()})
    return out


def check_against_fusion_cache(seed: int) -> float:
    """Max abs difference between research tight/global embeddings and the promoted fusion cache."""
    from featlib import load_cache_split

    data = load_research(seed)
    worst = 0.0
    for split in ("train", "val", "test"):
        ref = load_cache_split(seed, split, ("local", "global"))
        order = {m["bbox_id"]: i for i, m in enumerate(data[split]["lesion"].metas)}
        idx = [order[m["bbox_id"]] for m in ref.metas]
        for mine, theirs in (("tight_224", "local"), ("global_224", "global")):
            diff = (data[split]["lesion"].feats[mine][idx] - ref.feats[theirs]).abs().max().item()
            worst = max(worst, diff)
    return worst
