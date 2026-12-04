"""Frozen region nodes for the S4-lite model (plan_structure_model_2026-09-29.md, Phase A). CPU only.

For every three-finding lesion (VinDr train/val/test in Task3 order; CMMD three-finding lesions in CMMD order), built
from the frozen DINOv2-B token bands of the 2x window (window_bins.py) and the frozen own-view global feature:
  in    tokens inside the box (bands b0-b2, count-weighted mean)
  near  0-3 mm outside the box (b3-b4)
  mid   3-8 mm (b5-b6)
  far   > 8 mm (b7)
  ccp   in - near     (zero-sum lesion-surround contrast, the CCP vector)
  grad  near - far    (zero-sum context gradient)
  glob  own-view whole mammogram, [CLS; mean] at 224 px (1536-d)
Differences are taken on raw band means, then every node is l2-normalised. A node whose bands hold no token is zero
with mask 0. Output: data/cache/research_2026_09/ft/nodes_dinov2_b.pt
  {"vindr": {"bands": [N, 6, 768], "glob": [N, 1536], "mask": [N, 7]}, "cmmd": {...}, "vindr_keys", "cmmd_keys", "names"}
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parents[1]))
from build_window_cache import OUT as WIN  # noqa: E402
from exp10_final_system import feats_all  # noqa: E402
from external_cmmd import CMMD  # noqa: E402
from rcache import CACHE  # noqa: E402
from task3 import L3, Task3  # noqa: E402

NAMES = ("in", "near", "mid", "far", "ccp", "grad", "glob")
GROUPS = {"in": (0, 1, 2), "near": (3, 4), "mid": (5, 6), "far": (7,)}


def nodes(S: torch.Tensor, n: torch.Tensor, glob: torch.Tensor) -> dict[str, torch.Tensor]:
    means, ok = {}, {}
    for name, bands in GROUPS.items():
        cnt = n[:, list(bands)].sum(1)
        means[name] = S[:, list(bands)].sum(1) / cnt.clamp_min(1)[:, None]
        ok[name] = cnt > 0
    means["ccp"], ok["ccp"] = means["in"] - means["near"], ok["in"] & ok["near"]
    means["grad"], ok["grad"] = means["near"] - means["far"], ok["near"] & ok["far"]
    bands = torch.stack([F.normalize(means[k], dim=-1) * ok[k][:, None] for k in NAMES[:6]], 1)
    mask = torch.stack([ok[k] for k in NAMES[:6]] + [torch.ones(len(S), dtype=torch.bool)], 1).float()
    return {"bands": bands.half(), "glob": F.normalize(glob.float(), dim=-1).half(), "mask": mask}


def main() -> None:
    t = Task3()
    rec = t.idx["train"] + t.idx["val"] + t.idx["test"]
    b = torch.load(WIN / "bins_dinov2_b.pt", weights_only=False)
    assert b["vindr_keys"] == [t.records[i]["key"] for i in rec]
    g = feats_all("dinov2_b")["global_224"][rec]
    cm = CMMD()
    keep = [i for i, m in enumerate(cm.metas) if m["finding_categories"] in L3]
    assert b["cmmd_keys"] == [cm.rows[i]["box_id"] for i in keep]
    gc = cm.frozen("dinov2_b", "global_224")[keep]
    out = {"vindr": nodes(b["vindr"]["S"], b["vindr"]["n"], g), "cmmd": nodes(b["cmmd"]["S"], b["cmmd"]["n"], gc),
           "vindr_keys": b["vindr_keys"], "cmmd_keys": b["cmmd_keys"], "names": NAMES}
    torch.save(out, CACHE / "ft" / "nodes_dinov2_b.pt")
    for k in ("vindr", "cmmd"):
        print(k, tuple(out[k]["bands"].shape), "node availability", out[k]["mask"].mean(0).numpy().round(3).tolist())


if __name__ == "__main__":
    main()
