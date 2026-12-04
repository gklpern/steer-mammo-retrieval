"""Single-model fine-tuning (phase started 2026-09-29): data, LoRA encoder, retrieval evaluation.

Input -> output
  lesion crop (box on a mammogram) -> DINOv2 + LoRA -> [CLS; mean patch] -> projection -> z (l2, used for retrieval)
                                                                                   z -> finding logits (3)
                                                                                   z -> BI-RADS logits (optional)
Training crops are jittered boxes cut on the GPU from the 1.8x window cache (build_ft_cache.py). Evaluation uses the
tight 224 crops of the research cache (VinDr val/test) and of the CMMD cache, as for all earlier baselines.
"""
from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

sys.path.append(str(Path(__file__).resolve().parents[1]))
from cmmd_split import cmmd_halves  # noqa: E402
from embed_frozen_backbones import MEAN, STD, TIMM  # noqa: E402
from external_cmmd import CMMD  # noqa: E402
from featlib import RESEARCH_ROOT, evaluate_sim, read_csv  # noqa: E402
from rcache import CACHE  # noqa: E402
from task3 import L3, Task3, summarize, targets  # noqa: E402

OUT_ROOT = RESEARCH_ROOT / "single"
WIN = 448


def birads_value(raw: object) -> float:
    """'BI-RADS 4' (VinDr) or 'BIRADS4' (CMMD) -> 4.0; NaN if missing."""
    m = re.search(r"(\d)", str(raw or ""))
    return float(m.group(1)) if m else float("nan")


def _codes(metas: list[dict[str, object]], key: str) -> torch.Tensor:
    lookup: dict[str, int] = {}
    return torch.tensor([lookup.setdefault(str(m[key]), len(lookup)) for m in metas])


class Data:
    """Train windows (uint8, on the GPU) with box coordinates in window pixels; tight eval crops for val/test/CMMD."""

    def __init__(self, device: torch.device, win_name: str = "window18_448", eval_size: int = 224) -> None:
        self.task = t = Task3()
        rec = t.idx["train"] + t.idx["val"] + t.idx["test"]
        meta = read_csv(CACHE / "ft" / ("meta.csv" if win_name == "window18_448" else f"meta_{win_name}.csv"))
        assert [m["key"] for m in meta] == [t.records[i]["key"] for i in rec]
        ntr = len(t.idx["train"])
        win = np.load(CACHE / "ft" / f"{win_name}.npy", mmap_mode="r")
        self.win_size = int(win.shape[1])
        self.win = torch.from_numpy(np.array(win[:ntr])).to(device)
        boxes = []
        for m in meta[:ntr]:
            cx1, cy1, cx2, cy2 = (float(m[k]) for k in ("crop_x1", "crop_y1", "crop_x2", "crop_y2"))
            # same integer rounding as the tight crop (clip_box)
            bx1, by1 = math.floor(float(m["box_x1"])), math.floor(float(m["box_y1"]))
            bx2, by2 = math.ceil(float(m["box_x2"])), math.ceil(float(m["box_y2"]))
            sx, sy = self.win_size / (cx2 - cx1), self.win_size / (cy2 - cy1)
            boxes.append([(bx1 - cx1) * sx, (by1 - cy1) * sy, (bx2 - cx1) * sx, (by2 - cy1) * sy])
        self.box = torch.tensor(boxes, device=device).clamp(0, self.win_size)
        mt = t.metas["train"]
        self.n = ntr
        self.y = targets(mt).to(device)
        self.birads = torch.tensor([birads_value(m.get("birads")) for m in mt], device=device)
        self.group = {k: _codes(mt, k).to(device) for k in ("patient_id", "study_id", "image_id")}
        tight = np.load(CACHE / f"tight_{eval_size}.npy", mmap_mode="r")
        self.eval_u8 = {"val": np.asarray(tight[t.idx["val"]]), "test": np.asarray(tight[t.idx["test"]])}
        self.metas = {"val": t.metas["val"], "test": t.metas["test"]}
        cm = CMMD()
        keep = [i for i, m in enumerate(cm.metas) if m["finding_categories"] in L3]
        self.eval_u8["cmmd"] = cm.array(f"tight_{eval_size}")[keep]
        self.metas["cmmd"] = [cm.metas[i] for i in keep]
        self.cmmd_halves = cmmd_halves()
        self.nodes = None
        self.teacher = None
        self.y4 = torch.cat([self.y, torch.zeros(self.n, 1, device=device)], 1)  # relevance labels (+ FA column, S14)
        self._train_metas = list(mt)

    def add_fa_aux(self, device: torch.device) -> None:
        """Append the focal-asymmetry-only train lesions (build_fa_cache.py) as auxiliary training items."""
        meta = read_csv(CACHE / "ft" / "meta_fa.csv")
        win = np.load(CACHE / "ft" / "window18_448_fa.npy")
        assert win.shape[1] == self.win_size, "FA cache must match the training window size"
        boxes = []
        for m in meta:
            cx1, cy1, cx2, cy2 = (float(m[k]) for k in ("crop_x1", "crop_y1", "crop_x2", "crop_y2"))
            bx1, by1 = math.floor(float(m["box_x1"])), math.floor(float(m["box_y1"]))
            bx2, by2 = math.ceil(float(m["box_x2"])), math.ceil(float(m["box_y2"]))
            sx, sy = self.win_size / (cx2 - cx1), self.win_size / (cy2 - cy1)
            boxes.append([(bx1 - cx1) * sx, (by1 - cy1) * sy, (bx2 - cx1) * sx, (by2 - cy1) * sy])
        k = len(meta)
        self.win = torch.cat([self.win, torch.from_numpy(win).to(device)])
        self.box = torch.cat([self.box, torch.tensor(boxes, device=device).clamp(0, self.win_size)])
        self.y = torch.cat([self.y, torch.zeros(k, self.y.shape[1], device=device)])
        fa = torch.zeros(k, 4, device=device)
        fa[:, 3] = 1.0
        self.y4 = torch.cat([self.y4, fa])
        self.birads = torch.cat([self.birads, torch.tensor([birads_value(m["birads"]) for m in meta], device=device)])
        allm = self._train_metas + [{"patient_id": m["patient_id"], "study_id": m["study_id"], "image_id": m["image_id"]} for m in meta]
        self.group = {key: _codes(allm, key).to(device) for key in ("patient_id", "study_id", "image_id")}
        self.n += k

    def load_teacher(self, device: torch.device) -> None:
        """Out-of-fold W3 committee embeddings of the train split (S9); also the patient-level CV fold of every item."""
        fo = torch.load(RESEARCH_ROOT / "task3" / "exp34_w3_aqe" / "fold_embeddings_w3.pt", weights_only=False)
        d = fo[0]["held"].shape[0] * fo[0]["held"].shape[2]
        t = torch.zeros(self.n, d)
        for k, v in fo.items():
            z = F.normalize(v["held"].float(), dim=-1)            # [heads, n_held, 384]
            t[v["held_idx"]] = F.normalize(z.permute(1, 0, 2).reshape(z.shape[1], -1), dim=-1)
        assert bool((t.norm(dim=1) > 0.5).all()), "every train item needs an out-of-fold teacher embedding"
        self.teacher = t.to(device)
        self.fold = torch.from_numpy(self.task.folds).long().to(device)

    def load_teacher_raw(self, device: torch.device) -> None:
        """Label-free teacher (S9b): raw W3 features of the 9 frozen backbones, train-centred blocks, no heads."""
        from build_window_cache import OUT as WIN
        from exp10_final_system import FROZEN, feats_all
        t = self.task
        rec = t.idx["train"]
        keys = [t.records[i]["key"] for i in t.idx["train"] + t.idx["val"] + t.idx["test"]]
        blocks = []
        for b in FROZEN:
            tight = feats_all(b)["tight_224"][rec].float()
            w = torch.load(WIN / f"feat_{b}.pt", weights_only=False)
            assert w["vindr_keys"] == keys
            zin, zr = w["vindr"]["zin"][: self.n].float(), w["vindr"]["zring"][: self.n].float()
            for x in (tight, F.normalize(zin, dim=-1), F.normalize(zin - zr, dim=-1)):
                blocks.append(F.normalize(x - x.mean(0, keepdim=True), dim=-1))
        self.teacher = F.normalize(torch.cat(blocks, 1), dim=-1).to(device)
        self.fold = None

    def load_nodes(self, device: torch.device, shuffle_seed: int | None = None) -> None:
        """Frozen region nodes (region_nodes.py). shuffle_seed: every lesion gets the nodes of another patient's lesion
        of the same split (context-content control); the train permutation is redrawn per batch in train_ft.py."""
        nd = torch.load(CACHE / "ft" / "nodes_dinov2_b.pt", weights_only=False)
        t = self.task
        ntr, nva = len(t.idx["train"]), len(t.idx["val"])
        assert nd["vindr_keys"] == [t.records[i]["key"] for i in t.idx["train"] + t.idx["val"] + t.idx["test"]]
        cut = {"train": slice(0, ntr), "val": slice(ntr, ntr + nva), "test": slice(ntr + nva, None)}
        self.nodes = {sp: {k: v[sl] for k, v in nd["vindr"].items()} for sp, sl in cut.items()}
        self.nodes["cmmd"] = dict(nd["cmmd"])
        self.nodes["train"] = {k: v.to(device) for k, v in self.nodes["train"].items()}
        self.node_shuffle = shuffle_seed is not None
        self.node_perm = {}
        if self.node_shuffle:
            g = torch.Generator().manual_seed(shuffle_seed)
            for sp in ("val", "test", "cmmd"):
                pats = [str(m["patient_id"]) for m in self.metas[sp]]
                perm = other_patient_perm(pats, g)
                self.node_perm[sp] = perm
                self.nodes[sp] = {k: v[perm] for k, v in self.nodes[sp].items()}


def other_patient_perm(pats: list[str], g: torch.Generator) -> torch.Tensor:
    """Random permutation whose image of every item belongs to another patient (retries on collisions)."""
    n = len(pats)
    perm = torch.randperm(n, generator=g).tolist()
    for _ in range(100):
        bad = [i for i in range(n) if pats[perm[i]] == pats[i]]
        if not bad:
            break
        for i in bad:
            j = int(torch.randint(n, (1,), generator=g))
            perm[i], perm[j] = perm[j], perm[i]
    return torch.tensor(perm)


@dataclass
class Aug:
    scale: tuple[float, float] = (0.85, 1.3)
    aspect: float = 0.1  # log-aspect jitter
    shift: float = 0.15  # centre shift, fraction of box side
    flip: bool = True
    gamma: float = 0.25  # log-gamma range
    contrast: float = 0.15
    brightness: float = 0.08
    on: bool = True


def train_crops(data: Data, idx: torch.Tensor, g: torch.Generator, aug: Aug, return_rois: bool = False, out_size: int = 224):
    """Jittered box crops [B, 1, 224, 224] in [0, 1] from the window cache (with return_rois: also the crop boxes in
    window pixels [B, 4] and the horizontal-flip mask [B])."""
    dev = data.win.device
    WIN = data.win_size
    b = len(idx)
    box = data.box[idx]
    w, h = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
    cx, cy = (box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2

    def u(lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(b, device=dev, generator=g)

    if aug.on:
        s, a = u(*aug.scale), torch.exp(u(-aug.aspect, aug.aspect))
        cx, cy = cx + u(-aug.shift, aug.shift) * w, cy + u(-aug.shift, aug.shift) * h
        w, h = w * s * a, h * s / a
    rois = torch.stack([torch.arange(b, device=dev, dtype=torch.float), (cx - w / 2).clamp(0, WIN - 1), (cy - h / 2).clamp(0, WIN - 1),
                        (cx + w / 2).clamp(1, WIN), (cy + h / 2).clamp(1, WIN)], 1)
    x = roi_align(data.win[idx][:, None].float() / 255.0, rois, output_size=out_size, spatial_scale=1.0, sampling_ratio=2, aligned=True)
    f = torch.zeros(b, dtype=torch.bool, device=dev)
    if aug.on:
        if aug.flip:
            f = torch.rand(b, device=dev, generator=g) < 0.5
            x = torch.where(f[:, None, None, None], x.flip(-1), x)
        gam = torch.exp(u(-aug.gamma, aug.gamma))[:, None, None, None]
        x = x.clamp_min(1e-4) ** gam
        m = x.mean((2, 3), keepdim=True)
        x = (x - m) * (1 + u(-aug.contrast, aug.contrast))[:, None, None, None] + m + u(-aug.brightness, aug.brightness)[:, None, None, None]
    if return_rois:
        return x.clamp(0, 1), rois[:, 1:], f
    return x.clamp(0, 1)


SCANNERS = ("Mammomat Inspiration", "Planmed Nuance", "GIOTTO IMAGE 3DL", "GIOTTO CLASS")


def scanner_of(image_ids: list[str]) -> torch.Tensor:
    """VinDr scanner model index per image (metadata.csv, Manufacturer's Model Name); -1 if unknown."""
    from featlib import META_CSV
    lut = {r["SOP Instance UID"]: r["Manufacturer's Model Name"] for r in read_csv(META_CSV)}
    return torch.tensor([SCANNERS.index(lut[i]) if lut.get(i) in SCANNERS else -1 for i in image_ids])


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float) -> torch.Tensor:
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        return -ctx.lam * g, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    return _GradReverse.apply(x, lam)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(self.drop(x), self.a), self.b) * self.scale


class Encoder(nn.Module):
    """DINOv2 (frozen) with LoRA on the linear layers of every block; rank 0 = frozen encoder."""

    def __init__(self, name: str = "dinov2_b", rank: int = 16, alpha: float = 16.0, dropout: float = 0.1,
                 targets_: tuple[str, ...] = ("qkv", "proj", "fc1", "fc2"), grad_ckpt: bool = False, img_size: int = 224) -> None:
        super().__init__()
        import timm

        self.vit = timm.create_model(TIMM[name], pretrained=True, num_classes=0, img_size=img_size)
        self.vit.requires_grad_(False)
        self.n_prefix = self.vit.num_prefix_tokens
        self.dim = self.vit.embed_dim
        if rank > 0:
            for blk in self.vit.blocks:
                for parent, attr in ((blk.attn, "qkv"), (blk.attn, "proj"), (blk.mlp, "fc1"), (blk.mlp, "fc2")):
                    if attr in targets_:
                        setattr(parent, attr, LoRALinear(getattr(parent, attr), rank, alpha, dropout))
        if grad_ckpt:
            self.vit.set_grad_checkpointing(True)
        self.register_buffer("mean", MEAN.clone(), persistent=False)
        self.register_buffer("std", STD.clone(), persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [B, 1, 224, 224] in [0, 1] -> CLS [B, d], patch tokens [B, T, d]."""
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        tok = self.vit.forward_features(x)
        return tok[:, 0], tok[:, self.n_prefix:]


class RegionBranch(nn.Module):
    """Frozen region nodes -> one context vector by single-query attention pooling (MIL-PF style aggregator).

    nodes: bands [B, 6, 768] (in, near, mid, far, ccp, grad), glob [B, 1536], mask [B, 7]. Returns g [B, H] and the
    attention weights over the 7 nodes (used for the audit)."""

    def __init__(self, hidden: int = 384, dims: tuple[int, ...] = (768,) * 6 + (1536,), node_drop: float = 0.2) -> None:
        super().__init__()
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(d, hidden), nn.LayerNorm(hidden)) for d in dims])
        self.node_type = nn.Parameter(torch.zeros(len(dims), hidden))
        self.query = nn.Parameter(torch.randn(hidden) * 0.02)
        self.key = nn.Linear(hidden, hidden)
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.node_drop = node_drop

    def forward(self, bands: torch.Tensor, glob: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = [self.proj[k](bands[:, k].float()) for k in range(bands.shape[1])] + [self.proj[-1](glob.float())]
        h = torch.stack(h, 1) + self.node_type
        m = mask.float()
        if self.training and self.node_drop > 0:  # drop whole nodes, keep at least one
            keep = (torch.rand_like(m) > self.node_drop).float()
            m2 = m * keep
            m = torch.where(m2.sum(1, keepdim=True) > 0, m2, m)
        att = (self.key(h) @ self.query) / h.shape[-1] ** 0.5
        att = att.masked_fill(m == 0, -1e4).softmax(1)
        return self.out((att[..., None] * h).sum(1)), att


class RetrievalNet(nn.Module):
    """Encoder + projection (the frozen-head design: Linear-LN-GELU, width 384) + finding / BI-RADS heads.

    axis=True adds the suspicion axis of the steerable model: a scalar s read from the encoder features, ordinal
    cut-points for BI-RADS 3 | 4 | 5 (cumulative link) and the bandwidth rho of the suspicion kernel exp(-ds^2 / 2 rho^2).
    """

    def __init__(self, enc: Encoder, hidden: int = 384, n_find: int = 3, n_birads_out: int = 0, axis: bool = False,
                 region: bool = False, node_drop: float = 0.2, loc: bool = False, adv: bool = False, film: bool = False) -> None:
        super().__init__()
        self.enc = enc
        self.film = None
        if film:  # S15 (YOTO baseline): FiLM conditioning of the projection on the trade-off w, identity at start
            self.film = nn.Sequential(nn.Linear(5, 64), nn.GELU(), nn.Linear(64, 2 * hidden))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
        self.adv = None
        if adv:  # Stage 5: scanner discriminator on [GRL(z); finding labels]
            self.adv = nn.Sequential(nn.Linear(hidden + n_find, 128), nn.GELU(), nn.Linear(128, len(SCANNERS)))
        self.loc = None
        if loc:  # S5: regress the true box inside the crop, as (cx, cy, log w, log h) in crop units
            n_tok = enc.vit.patch_embed.num_patches
            self.loc = nn.Sequential(nn.Linear(enc.dim, 32), nn.GELU())
            self.loc_out = nn.Sequential(nn.Linear(32 * n_tok, 256), nn.GELU(), nn.Linear(256, 4))
        self.proj = nn.Sequential(nn.Linear(2 * enc.dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.find = nn.Linear(hidden, n_find)
        self.birads = nn.Linear(hidden, n_birads_out) if n_birads_out else None
        self.region = None
        if region:  # S4-lite: late fusion of the lesion path with the region branch; W_diff for the alignment term
            self.region = RegionBranch(hidden, node_drop=node_drop)
            self.fuse = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
            self.w_diff = nn.Linear(hidden, hidden, bias=False)
        self.axis = None
        if axis:
            self.axis = nn.Sequential(nn.Linear(2 * enc.dim + (hidden if region else 0), 128), nn.GELU(), nn.Linear(128, 1))
            self.cut = nn.Parameter(torch.tensor([-1.0, 0.7]))
            self.log_rho = nn.Parameter(torch.zeros(()))

    def thresholds(self) -> torch.Tensor:
        return torch.stack([self.cut[0], self.cut[0] + F.softplus(self.cut[1])])

    def condition(self, h: torch.Tensor, w: torch.Tensor | float) -> torch.Tensor:
        """YOTO baseline: z(w) = l2(h * (1 + gamma(w)) + beta(w)).
        h: [n, d]. w: a float (returns [n, d]) or a tensor [m] of trade-offs (returns [m, n, d], every w against every h)."""
        wt = torch.as_tensor(w, dtype=torch.float32, device=h.device).reshape(-1)
        e = torch.stack([wt, torch.sin(math.pi * wt), torch.cos(math.pi * wt), torch.sin(2 * math.pi * wt),
                         torch.cos(2 * math.pi * wt)], -1)
        gam, bet = self.film(e).float().chunk(2, -1)                        # [m, d] each
        z = F.normalize(h.float()[None] * (1 + gam[:, None]) + bet[:, None], dim=-1)   # [m, n, d]
        return z[0] if not torch.is_tensor(w) or torch.as_tensor(w).dim() == 0 else z

    def rho(self) -> torch.Tensor:
        return self.log_rho.exp()

    def forward(self, x: torch.Tensor, nodes: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        cls, patch = self.enc(x)
        f = F.normalize(torch.cat([F.normalize(cls.float(), dim=-1), F.normalize(patch.mean(1).float(), dim=-1)], 1), dim=-1)
        h = self.proj(f)
        out = {}
        axis_in = f
        if self.region is not None:
            g, att = self.region(*nodes)
            out.update({"z_t": F.normalize(h, dim=-1), "u": self.w_diff(g), "att": att})
            axis_in = torch.cat([f, g], 1)
            h = self.fuse(torch.cat([h, g], 1))
        z = F.normalize(h, dim=-1)
        out.update({"z": z, "h": h, "find": self.find(z)})
        if self.loc is not None:
            out["loc"] = self.loc_out(self.loc(patch.float()).flatten(1))
        if self.birads is not None:
            out["birads"] = self.birads(z)
        if self.axis is not None:
            out["s"] = self.axis(axis_in).squeeze(-1)
        return out


def steer_sim(z: torch.Tensor, s: torch.Tensor, w: float, rho: float) -> torch.Tensor:
    """sim_w = w * cos(z_i, z_j) + (1 - w) * exp(-(s_i - s_j)^2 / (2 rho^2)): same form as the clinical relevance R_w."""
    return w * (z @ z.T) + (1 - w) * torch.exp(-(s[:, None] - s[None, :]) ** 2 / (2 * rho ** 2))


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):  # average ranks of ties
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    return float(np.corrcoef(_ranks(a[ok]), _ranks(b[ok]))[0, 1])


def auc(score: np.ndarray, pos: np.ndarray) -> float:
    """Mann-Whitney AUC of score for the positive class (bool mask)."""
    r = _ranks(score) + 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@torch.no_grad()
def embed(net: RetrievalNet, u8: np.ndarray, device: torch.device, bs: int = 128, nodes: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    net.eval()
    outs: dict[str, list[torch.Tensor]] = {}
    for s in range(0, len(u8), bs):
        x = torch.from_numpy(np.ascontiguousarray(u8[s:s + bs])).to(device).float().div(255.0)[:, None]
        nd = None if nodes is None else tuple(nodes[k][s:s + bs].to(device) for k in ("bands", "glob", "mask"))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            o = net(x) if nd is None else net(x, nd)
        for k, v in o.items():
            outs.setdefault(k, []).append(v.float().cpu())
    return {k: torch.cat(v) for k, v in outs.items()}


def retrieval_metrics(z: torch.Tensor, metas: list[dict[str, object]], sim: torch.Tensor | None = None) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """J / mAP@10 / macro / per-finding AP, BI-RADS top-1, P@5, MAD@5 and (CMMD) pathology agreement in the top 5."""
    res = evaluate_sim(z @ z.T if sim is None else sim, metas)
    s = summarize(res.per_query, metas)
    per = dict(res.per_query)
    s["birads_top1"] = float(np.nanmean(per["birads_top1"]))
    s["birads_p5"] = float(np.nanmean(per["birads_p5"]))
    b = np.array([birads_value(m.get("birads")) for m in metas])
    top5 = res.ranked[:, :5].numpy()
    per["birads_mad5"] = np.nanmean(np.abs(b[top5] - b[:, None]), 1)
    s["birads_mad5"] = float(np.nanmean(per["birads_mad5"]))
    if "pathology" in metas[0]:
        p = np.array([str(m["pathology"]) for m in metas])
        agree = (p[top5] == p[:, None]).mean(1)
        per["path_agree5"] = agree
        s["path_p5"] = float(agree.mean())
        s["path_macro_p5"] = float(np.mean([agree[p == c].mean() for c in np.unique(p)]))
    return s, per
