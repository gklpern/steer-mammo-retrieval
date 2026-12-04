"""Heads for the three-finding task that accept extra per-item inputs (e.g. a physical scale vector).

HeadX = the orthogonal ROI+global head of heads.py plus an optional extra branch:
    z = normalize( fusion([u_perp ; a]) + tanh(g) * phi_x(x_extra) ),   g initialised to 0,
so a new input starts with no effect and the head can only use it if training finds it useful.
Training recipe identical to heads.train_head (AdamW 1e-3 / 1e-4, batch 128, <= 60 epochs, patience 10,
class-weighted multi-label BCE, validation selection 0.5*mAP@10 + 0.5*macro mAP@10).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from featlib import evaluate_emb, selection_score, set_seed
from heads import _block, pos_weight


class HeadX(nn.Module):
    def __init__(self, variant: str, local_dim: int, aux_dim: int, extra_dim: int = 0, hidden: int = 384, n_out: int = 3):
        super().__init__()
        self.variant = variant
        self.local_proj = _block(local_dim, hidden)
        if variant == "orthogonal":
            self.aux_proj = _block(aux_dim, hidden)
            self.fusion = _block(hidden * 2, hidden)
        self.extra_dim = extra_dim
        if extra_dim:
            self.extra_proj = nn.Sequential(nn.Linear(extra_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
            self.gate = nn.Parameter(torch.zeros(1))
        self.classifier = nn.Linear(hidden, n_out)

    def forward(self, local: torch.Tensor, aux: torch.Tensor, extra: torch.Tensor | None = None):
        lz = self.local_proj(local)
        if self.variant == "orthogonal":
            az = self.aux_proj(aux)
            au = F.normalize(az, dim=-1)
            lz = lz - (lz * au).sum(-1, keepdim=True) * au
            h = self.fusion(torch.cat([lz, az], dim=-1))
        else:
            h = lz
        if self.extra_dim:
            h = h + torch.tanh(self.gate) * self.extra_proj(extra)
        z = F.normalize(h.float(), dim=-1)
        return self.classifier(z), z


@torch.inference_mode()
def embedx(head: HeadX, local, aux, extra, dev) -> torch.Tensor:
    head.eval()
    _, z = head(local.to(dev), aux.to(dev), extra.to(dev) if extra is not None else None)
    return z.cpu()


def fit_headx_pairs(variant: str, train: tuple, val: tuple, partner: torch.Tensor, seed: int, data_seed: int, beta: float = 0.3,
                    tau: float = 0.1, hidden: int = 384, epochs: int = 60, patience: int = 10, lr: float = 1e-3,
                    weight_decay: float = 1e-4, batch_size: int = 128, device: str = "cuda") -> "FitOut":
    """fit_headx plus a cross-view InfoNCE term.

    partner[i] = index (within the training arrays) of item i's positive partner, or -1. For every item of a batch
    that has a partner, the partner is embedded too and InfoNCE (temperature tau) pulls the pair together against
    the other partners of the batch. Loss = BCE + beta * InfoNCE.
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    tl, ta, ty = train
    head = HeadX(variant, tl.shape[1], ta.shape[1], 0, hidden, ty.shape[1]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    pw = pos_weight(ty).to(dev)
    gen = torch.Generator().manual_seed(data_seed)
    best, best_epoch, stale, best_state = -1.0, 0, 0, None
    for epoch in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(tl.shape[0], generator=gen)
        for s in range(0, len(perm), batch_size):
            idx = perm[s: s + batch_size]
            logits, z = head(tl[idx].to(dev), ta[idx].to(dev))
            loss = F.binary_cross_entropy_with_logits(logits, ty[idx].to(dev), pos_weight=pw)
            has = partner[idx] >= 0
            if beta > 0 and has.sum() > 1:
                a_idx, p_idx = idx[has], partner[idx][has]
                _, za = head(tl[a_idx].to(dev), ta[a_idx].to(dev))
                _, zp = head(tl[p_idx].to(dev), ta[p_idx].to(dev))
                logits_c = za @ zp.T / tau
                tgt = torch.arange(len(a_idx), device=dev)
                loss = loss + beta * 0.5 * (F.cross_entropy(logits_c, tgt) + F.cross_entropy(logits_c.T, tgt))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        vz = embedx(head, val[0], val[1], None, dev)
        score = selection_score(evaluate_emb(vz, val[3]))
        if score > best:
            best, best_epoch, stale, best_state = score, epoch, 0, copy.deepcopy(head.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    head.load_state_dict(best_state)
    return FitOut(head, best_epoch, best)


@dataclass
class FitOut:
    head: HeadX
    best_epoch: int
    val_score: float


def fit_headx(variant: str, train: tuple, val: tuple, seed: int, data_seed: int, extra_dim: int = 0, hidden: int = 384,
              epochs: int = 60, patience: int = 10, lr: float = 1e-3, weight_decay: float = 1e-4, batch_size: int = 128,
              device: str = "cuda") -> FitOut:
    """train = (local, aux, extra_or_None, targets); val = (local, aux, extra_or_None, metas)."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    tl, ta, tx, ty = train
    head = HeadX(variant, tl.shape[1], ta.shape[1], extra_dim, hidden, ty.shape[1]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    pw = pos_weight(ty).to(dev)
    gen = torch.Generator().manual_seed(data_seed)
    best, best_epoch, stale, best_state = -1.0, 0, 0, None
    for epoch in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(tl.shape[0], generator=gen)
        for s in range(0, len(perm), batch_size):
            idx = perm[s: s + batch_size]
            logits, _ = head(tl[idx].to(dev), ta[idx].to(dev), tx[idx].to(dev) if tx is not None else None)
            loss = F.binary_cross_entropy_with_logits(logits, ty[idx].to(dev), pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        vz = embedx(head, val[0], val[1], val[2], dev)
        score = selection_score(evaluate_emb(vz, val[3]))
        if score > best:
            best, best_epoch, stale, best_state = score, epoch, 0, copy.deepcopy(head.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    head.load_state_dict(best_state)
    return FitOut(head, best_epoch, best)
