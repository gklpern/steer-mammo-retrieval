"""Heads with zero-sum radial pooling (method M10, ZSRP) over the radial token bands of window_bins.py.

For a lesion, band means m_b (b = 0..7; inside core/middle/rim, outside 0-1.5, 1.5-3, 3-5, 5-8, >8 mm) and the in-box
mean z_in are pooled into K profiles
    z_j = sum_b a_jb m_b,   a_j = (theta_j - mean_{b available} theta_jb) * 1[b available]      (zero-sum mode)
so sum_b a_jb = 0 for every lesion and z_j is exactly invariant to an additive shift shared by all tokens of the
window (Proposition in the research log); l2 normalisation removes a global scale. Modes:
    zs    learned zero-sum profiles (theta is a trainable [K, 8] parameter per head)
    free  the same profiles without the zero-sum projection (control)
    ccp   fixed, count-weighted CCP profile: mean of the in-box bands minus mean of bands (0, 3] mm
The lesion input is x = [t ; z_in ; z_1 .. z_K] / ||.||, each part l2-normalised; the rest of the head is the orthogonal
ROI+global head of heads_task3.HeadX with the same training recipe.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from featlib import evaluate_emb, selection_score, set_seed
from heads import _block, pos_weight

N_BANDS = 8
INSIDE = (0, 1, 2)
RING3 = (3, 4)


def ccp_init(K: int) -> torch.Tensor:
    """Profile 1 = CCP-like (in-box bands +1/3, bands (0,3] mm -1/2); profile 2 = in-box vs 3-8 mm; further ones 0."""
    th = torch.zeros(K, N_BANDS)
    th[0, list(INSIDE)] = 1 / 3
    th[0, list(RING3)] = -1 / 2
    if K > 1:
        th[1, list(INSIDE)] = 1 / 3
        th[1, [5, 6]] = -1 / 2
    return th


OUTSIDE = (3, 4, 5, 6, 7)


class ZSPool(nn.Module):
    """Modes: ccp, zs, free (EXP40); ccp_aff, zs_aff (M12: contrast divided by the window's per-channel token std);
    sap, sap_free (M11: band-level signed attention, and its non-subtracted control)."""

    def __init__(self, mode: str, K: int, d_tok: int = 0):
        super().__init__()
        self.mode, self.K = mode, K
        if mode in ("zs", "free", "zs_aff"):
            self.theta = nn.Parameter(ccp_init(K))
        if mode in ("sap", "sap_free"):
            self.q_in = nn.Parameter(torch.zeros(K, d_tok))
            self.q_out = nn.Parameter(torch.zeros(K, d_tok))
            b_in = torch.zeros(K, N_BANDS)
            b_out = torch.full((K, N_BANDS), -4.0)
            b_out[:, list(RING3)] = 0.0              # start close to CCP: the outside attention sits on (0, 3] mm
            self.b_in, self.b_out = nn.Parameter(b_in), nn.Parameter(b_out)

    def _sap(self, m: torch.Tensor, avail: torch.Tensor, S: torch.Tensor, n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # attention logits from band means centred on the window mean: shift-invariant weights, so the signed
        # difference below is exactly invariant to an additive image-level shift (not only its expectation)
        mu = S.sum(1) / n.sum(1).clamp_min(1.0).unsqueeze(-1)
        mh = F.layer_norm(m - mu.unsqueeze(1), m.shape[-1:])
        logits = torch.einsum("kd,bnd->bkn", self.q_in, mh) / mh.shape[-1] ** 0.5
        ins = torch.zeros(N_BANDS, dtype=torch.bool, device=m.device)
        ins[list(INSIDE)] = True
        ok_in = (avail > 0) & ins                                               # [B, 8]
        ok_out = (avail > 0) & ~ins
        a = (logits + self.b_in).masked_fill(~ok_in.unsqueeze(1), float("-inf")).softmax(-1)
        lo = torch.einsum("kd,bnd->bkn", self.q_out, mh) / mh.shape[-1] ** 0.5
        has_out = ok_out.any(-1)
        lo = (lo + self.b_out).masked_fill(~ok_out.unsqueeze(1), float("-inf"))
        lo = torch.where(has_out[:, None, None], lo, torch.zeros_like(lo))      # no outside band: avoid NaN, weight 0
        b = lo.softmax(-1) * has_out[:, None, None].float()
        return torch.einsum("bkn,bnd->bkd", a, m), torch.einsum("bkn,bnd->bkd", b, m)

    def forward(self, S: torch.Tensor, n: torch.Tensor, sd: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """S [B, 8, D] band sums, n [B, 8] counts, sd [B, D] window token std -> (z_in [B, D], Z [B, K', D])."""
        avail = (n > 0).float()
        m = S / n.clamp_min(1.0).unsqueeze(-1)
        z_in = S[:, list(INSIDE)].sum(1) / n[:, list(INSIDE)].sum(1).clamp_min(1.0).unsqueeze(-1)
        if self.mode in ("sap", "sap_free"):
            pin, pout = self._sap(m, avail, S, n)
            return z_in, (pin - pout) if self.mode == "sap" else torch.cat([pin, pout], 1)
        if self.mode in ("ccp_aff", "zs_aff"):
            Z = self._linear(S, n, m, avail, z_in, "ccp" if self.mode == "ccp_aff" else "zs")
            return z_in, Z / sd.clamp_min(1e-4).unsqueeze(1)
        return z_in, self._linear(S, n, m, avail, z_in, self.mode)

    def _linear(self, S, n, m, avail, z_in, mode: str) -> torch.Tensor:
        """Band-linear pooling: fixed CCP profile, learned zero-sum profiles or unconstrained profiles -> [B, K', D]."""
        if mode == "ccp":
            ring = S[:, list(RING3)].sum(1) / n[:, list(RING3)].sum(1).clamp_min(1.0).unsqueeze(-1)
            no_ring = n[:, list(RING3)].sum(1) == 0
            if no_ring.any():  # fallback as in window_features.py: nearest outside band that has tokens
                for b in range(3, N_BANDS):
                    fill = no_ring & (n[:, b] > 0)
                    ring[fill] = m[fill, b]
                    no_ring = no_ring & ~fill
            return (z_in - ring).unsqueeze(1)
        th = self.theta.unsqueeze(0) * avail.unsqueeze(1)                       # [B, K, 8]
        if mode == "zs":
            mean = th.sum(-1, keepdim=True) / avail.sum(-1, keepdim=True).clamp_min(1.0).unsqueeze(1)
            th = (th - mean) * avail.unsqueeze(1)
        return torch.einsum("bkn,bnd->bkd", th, m)


class HeadZS(nn.Module):
    def __init__(self, mode: str, K: int, d_t: int, d_tok: int, d_aux: int, hidden: int = 384, n_out: int = 3):
        super().__init__()
        self.pool = ZSPool(mode, K, d_tok)
        k_eff = 1 if mode in ("ccp", "ccp_aff") else (2 * K if mode == "sap_free" else K)
        self.local_proj = _block(d_t + d_tok * (1 + k_eff), hidden)
        self.aux_proj = _block(d_aux, hidden)
        self.fusion = _block(hidden * 2, hidden)
        self.classifier = nn.Linear(hidden, n_out)

    def lesion_input(self, t, S, n, sd=None):
        z_in, Z = self.pool(S, n, sd)
        parts = [t, F.normalize(z_in, dim=-1)] + [F.normalize(Z[:, j], dim=-1) for j in range(Z.shape[1])]
        return F.normalize(torch.cat(parts, -1), dim=-1)

    def forward(self, t, aux, S, n, sd=None):
        lz = self.local_proj(self.lesion_input(t, S, n, sd))
        az = self.aux_proj(aux)
        au = F.normalize(az, dim=-1)
        lz = lz - (lz * au).sum(-1, keepdim=True) * au
        z = F.normalize(self.fusion(torch.cat([lz, az], -1)).float(), dim=-1)
        return self.classifier(z), z


@torch.inference_mode()
def embed_zs(head: HeadZS, t, aux, S, n, dev, bs: int = 256, sd=None) -> torch.Tensor:
    head.eval()
    out = []
    for s in range(0, t.shape[0], bs):
        sl = slice(s, s + bs)
        out.append(head(t[sl].to(dev), aux[sl].to(dev), S[sl].to(dev), n[sl].to(dev), None if sd is None else sd[sl].to(dev))[1].cpu())
    return torch.cat(out)


@dataclass
class FitZS:
    head: HeadZS
    best_epoch: int
    val_score: float


def fit_zs(mode: str, K: int, train: tuple, val: tuple, seed: int, data_seed: int, epochs: int = 60, patience: int = 10,
           lr: float = 1e-3, wd: float = 1e-4, bs: int = 128, device: str = "cuda") -> FitZS:
    """train = (t, aux, S, n[, sd], y); val = (t, aux, S, n[, sd], metas). Same recipe as heads_task3.fit_headx.
    sd (window token std) is needed only by the *_aff modes."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    t, a, S, n = train[:4]
    sd = train[4] if len(train) == 6 else None
    y = train[-1]
    vsd = val[4] if len(val) == 6 else None
    head = HeadZS(mode, K, t.shape[1], S.shape[2], a.shape[1], n_out=y.shape[1]).to(dev)
    params = [{"params": [p for nm, p in head.named_parameters() if not nm.startswith("pool.")], "weight_decay": wd},
              {"params": [p for nm, p in head.named_parameters() if nm.startswith("pool.")], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=lr)
    pw = pos_weight(y).to(dev)
    gen = torch.Generator().manual_seed(data_seed)
    best, best_epoch, stale, state = -1.0, 0, 0, None
    for epoch in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(t.shape[0], generator=gen)
        for s in range(0, len(perm), bs):
            i = perm[s: s + bs]
            logits, _ = head(t[i].to(dev), a[i].to(dev), S[i].to(dev), n[i].to(dev), None if sd is None else sd[i].to(dev))
            loss = F.binary_cross_entropy_with_logits(logits, y[i].to(dev), pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        score = selection_score(evaluate_emb(embed_zs(head, *val[:4], dev, sd=vsd), val[-1]))
        if score > best:
            best, best_epoch, stale, state = score, epoch, 0, copy.deepcopy(head.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    head.load_state_dict(state)
    return FitZS(head, best_epoch, best)
