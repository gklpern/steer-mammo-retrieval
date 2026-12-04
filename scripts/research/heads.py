"""Frozen-feature projection heads with the clean lesion-4 training recipe.

Mirrors ``train_mass_calc_negative_global_local_fusion.py`` (hidden 384, AdamW 1e-3/1e-4,
batch 128, <=60 epochs, patience 10, weighted multi-label BCE, validation selection
0.5*mAP@10 + 0.5*macro mAP@10) but accepts an arbitrary auxiliary tensor, so that
counterfactual auxiliary inputs can be substituted for the own-view global embedding.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from featlib import LABELS4, EvalResult, evaluate_emb, selection_score, set_seed


def _block(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o), nn.GELU())


class Head(nn.Module):
    """variant: local | orthogonal | concat | aux_only"""

    def __init__(self, variant: str, local_dim: int, aux_dim: int, hidden: int = 384, n_out: int = 4):
        super().__init__()
        self.variant = variant
        self.local_proj = _block(local_dim, hidden)
        if variant in {"orthogonal", "concat"}:
            self.aux_proj = _block(aux_dim, hidden)
            self.fusion = _block(hidden * 2, hidden)
        elif variant == "aux_only":
            self.aux_proj = _block(aux_dim, hidden)
        self.classifier = nn.Linear(hidden, n_out)

    def embed_raw(self, local: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        if self.variant == "local":
            return self.local_proj(local)
        if self.variant == "aux_only":
            return self.aux_proj(aux)
        lz = self.local_proj(local)
        az = self.aux_proj(aux)
        if self.variant == "orthogonal":
            au = F.normalize(az, dim=-1)
            lz = lz - (lz * au).sum(-1, keepdim=True) * au
        return self.fusion(torch.cat([lz, az], dim=-1))

    def forward(self, local: torch.Tensor, aux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = F.normalize(self.embed_raw(local, aux).float(), dim=-1)
        return self.classifier(z), z


@dataclass
class TrainOut:
    head: nn.Module
    best_epoch: int
    val_score: float
    val: EvalResult
    test: EvalResult | None
    test_emb: torch.Tensor | None
    val_emb: torch.Tensor


def pos_weight(targets: torch.Tensor) -> torch.Tensor:
    counts = targets.sum(0).clamp_min(1.0)
    return (targets.shape[0] - counts) / counts


@torch.inference_mode()
def embed(head: nn.Module, local: torch.Tensor, aux: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    head.eval()
    logits, z = head(local.to(device), aux.to(device))
    return logits.cpu(), z.cpu()


def train_head(
    variant: str,
    train: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    val: tuple[torch.Tensor, torch.Tensor, list[dict[str, object]]],
    test: tuple[torch.Tensor, torch.Tensor, list[dict[str, object]]] | None,
    seed: int,
    data_seed: int = 42,
    epochs: int = 60,
    patience: int = 10,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 128,
    hidden: int = 384,
    extra_loss: Callable[[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    extra_batches: Callable[[int], tuple[torch.Tensor, torch.Tensor] | None] | None = None,
    head: nn.Module | None = None,
    device: str = "cuda",
    verbose: bool = False,
    sampler: str = "shuffle",
    local_views: torch.Tensor | None = None,
    aug_p: float = 0.5,
) -> TrainOut:
    """train = (local, aux, targets); val/test = (local, aux, metas).

    extra_loss(head, logits, z, targets, ...) lets experiments add terms (e.g. outlier exposure).
    extra_batches(step) may return an additional (local, aux) batch of unlabeled samples that is
    passed to extra_loss via head (for negative-aware training).
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    tl, ta, ty = train
    if head is None:
        head = Head(variant, tl.shape[1], ta.shape[1], hidden, ty.shape[1])
    head = head.to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    pw = pos_weight(ty).to(dev)
    gen = torch.Generator().manual_seed(data_seed)
    best, best_epoch, stale, best_state = -1.0, 0, 0, None
    step = 0
    for epoch in range(1, epochs + 1):
        head.train()
        if sampler == "balanced":
            # multi-label inverse-frequency sampling with replacement (one epoch = N draws)
            w = (ty / ty.sum(0).clamp_min(1.0)).sum(1).clamp_min(1e-6)
            perm = torch.multinomial(w, tl.shape[0], replacement=True, generator=gen)
        else:
            perm = torch.randperm(tl.shape[0], generator=gen)
        for start in range(0, len(perm), batch_size):
            idx = perm[start : start + batch_size]
            l, a, y = tl[idx], ta[idx].to(dev), ty[idx].to(dev)
            if local_views is not None:
                # box-jitter augmentation: replace the ROI feature by a perturbed-box view
                swap = torch.rand(len(idx), generator=gen) < aug_p
                view = torch.randint(0, local_views.shape[1], (len(idx),), generator=gen)
                l = torch.where(swap[:, None], local_views[idx, view], l)
            l = l.to(dev)
            logits, z = head(l, a)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw)
            if extra_loss is not None:
                extra = extra_batches(step) if extra_batches is not None else None
                loss = loss + extra_loss(head, logits, z, y, extra)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
        _, vz = embed(head, val[0], val[1], dev)
        res = evaluate_emb(vz, val[2])
        score = selection_score(res)
        if verbose:
            print(f"  epoch {epoch} val_sel={score:.4f}")
        if score > best:
            best, best_epoch, stale = score, epoch, 0
            best_state = copy.deepcopy(head.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    head.load_state_dict(best_state)
    _, vz = embed(head, val[0], val[1], dev)
    vres = evaluate_emb(vz, val[2])
    tres, tz = None, None
    if test is not None:
        _, tz = embed(head, test[0], test[1], dev)
        tres = evaluate_emb(tz, test[2])
    return TrainOut(head.cpu(), best_epoch, best, vres, tres, tz, vz)
