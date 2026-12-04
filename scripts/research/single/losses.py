"""Losses of the single-model phase.

Findings (main objective): pos-weighted multi-label BCE, as in the frozen-head recipe.
BI-RADS (second objective, ordinal 3 < 4 < 5): squared EMD (Hou et al. 2017), CORN (Shi et al. 2021) or nominal CE.
Contrastive terms on the l2 embedding z, computed within the batch; pairs of the same patient, study or image are
removed from numerator and denominator, as in the retrieval protocol:
  supcon  positives = share >= 1 finding (Khosla et al. 2020, multi-label form)
  graded  KL(q || p): target neighbour distribution q_i = softmax_j(R_ij / tau) (or q_ij ~ R_ij^gamma) with the clinical
          relevance R_ij = w * Jaccard(F_i, F_j) + (1 - w) * exp(-(B_i - B_j)^2 / (2 sigma^2)),
          model distribution p_i = softmax_j(z_i . z_j / tau)
  steer   the same KL with a per-anchor trade-off w_i ~ U(w_lo, w_hi) and the factorised model similarity
          sim_w = w * cos(z_i, z_j) + (1 - w) * exp(-(s_i - s_j)^2 / (2 rho^2)) (s = scalar suspicion axis).
          With the softmax target the KL is zero iff sim_w = R_w + c_i on allowed pairs; both factors are realisable
          (the Jaccard/Tanimoto kernel is positive definite with unit diagonal, and s = (rho / sigma) B realises the
          BI-RADS kernel), so one model can be optimal for every w at once. At w = 1 with single-finding boxes the loss
          reduces to SupCon (L_out) up to the tiny target mass on negatives.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

BIRADS_MIN = 3  # VinDr lesion BI-RADS values are 3, 4, 5
NEG = -1e4  # finite "minus infinity": keeps logsumexp gradients finite for rows without allowed pairs


def pos_weight(y: torch.Tensor) -> torch.Tensor:
    n = y.sum(0).clamp_min(1.0)
    return (y.shape[0] - n) / n


def bce(logits: torch.Tensor, y: torch.Tensor, pw: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=pw)


def birads_loss(logits: torch.Tensor, b: torch.Tensor, kind: str) -> torch.Tensor:
    """logits: [B, 3] (emd, ce) or [B, 2] (corn); b: BI-RADS value (NaN = missing)."""
    ok = torch.isfinite(b)
    if not ok.any():
        return logits.sum() * 0.0
    k = (b[ok] - BIRADS_MIN).long()
    lg = logits[ok].float()
    if kind == "ce":
        return F.cross_entropy(lg, k)
    if kind == "emd":
        cdf_p = torch.cumsum(lg.softmax(-1), -1)
        cdf_t = torch.cumsum(F.one_hot(k, lg.shape[1]).float(), -1)
        return ((cdf_p - cdf_t) ** 2).sum(-1).mean()
    if kind == "corn":
        loss, n = lg.new_zeros(()), 0
        for j in range(lg.shape[1]):
            m = k >= j  # conditional training subset of task j: P(y > j | y >= j)
            if m.any():
                loss = loss + F.binary_cross_entropy_with_logits(lg[m, j], (k[m] > j).float(), reduction="sum")
                n += int(m.sum())
        return loss / max(n, 1)
    raise ValueError(kind)


def birads_expectation(logits: torch.Tensor, kind: str) -> torch.Tensor:
    """Expected BI-RADS value from the head's output."""
    if kind == "corn":
        p = torch.cumprod(torch.sigmoid(logits.float()), -1)  # P(y > j)
        return BIRADS_MIN + p.sum(-1)
    pr = logits.float().softmax(-1)
    return BIRADS_MIN + (pr * torch.arange(pr.shape[1], device=pr.device)).sum(-1)


def allowed_pairs(idx: torch.Tensor, group: dict[str, torch.Tensor]) -> torch.Tensor:
    """[B, B] mask: different item, patient, study and image."""
    ok = ~torch.eye(len(idx), dtype=torch.bool, device=idx.device)
    for codes in group.values():
        c = codes[idx]
        ok &= c[:, None] != c[None, :]
    return ok


def relevance_parts(y: torch.Tensor, b: torch.Tensor, sigma: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Jaccard of finding sets and Gaussian BI-RADS kernel exp(-(B_i - B_j)^2 / 2 sigma^2) (0 if a value is missing)."""
    inter = y @ y.T
    union = y.sum(1, keepdim=True) + y.sum(1)[None, :] - inter
    jac = inter / union.clamp_min(1e-6)
    db = b[:, None] - b[None, :]
    kb = torch.exp(-db ** 2 / (2 * sigma ** 2))
    kb = torch.where(torch.isfinite(kb), kb, torch.zeros_like(kb))
    return jac, kb


def relevance(y: torch.Tensor, b: torch.Tensor, w: float, sigma: float) -> torch.Tensor:
    """Clinical relevance R in [0, 1]: w * Jaccard of finding sets + (1 - w) * Gaussian BI-RADS kernel."""
    jac, kb = relevance_parts(y, b, sigma)
    return w * jac + (1 - w) * kb


def supcon(z: torch.Tensor, y: torch.Tensor, ok: torch.Tensor, tau: float) -> torch.Tensor:
    s = (z @ z.T).float() / tau
    s = s.masked_fill(~ok, NEG)
    logp = s - torch.logsumexp(s, 1, keepdim=True)
    pos = ((y @ y.T) > 0) & ok
    n = pos.sum(1)
    rows = n > 0
    if not rows.any():
        return z.sum() * 0.0
    lp = torch.where(pos, logp, torch.zeros_like(logp))
    return -(lp.sum(1)[rows] / n[rows]).mean()


def graded_kl(z: torch.Tensor, r: torch.Tensor, ok: torch.Tensor, tau: float, gamma: float, target: str = "softmax") -> torch.Tensor:
    """KL(q || p) with the relevance target q (see kl_rank) and p_ij = softmax_j(z_i . z_j / tau), over allowed pairs."""
    return kl_rank(z @ z.T, r, ok, tau, gamma, target)


def steer_kl(z: torch.Tensor, s: torch.Tensor, rho: torch.Tensor, y: torch.Tensor, b: torch.Tensor, ok: torch.Tensor,
             w: torch.Tensor, tau: float, gamma: float, sigma: float, target: str = "softmax") -> torch.Tensor:
    """Steerable graded contrastive loss. Each anchor i draws its own trade-off w_i; target and model similarity share
    one form:  R_w = w * Jaccard + (1 - w) * K_BI-RADS  and  sim_w = w * cos(z_i, z_j) + (1 - w) * exp(-ds^2 / 2 rho^2).
    If cos matches the Jaccard and the suspicion kernel matches the BI-RADS kernel, sim_w = R_w for every w at once."""
    jac, kb = relevance_parts(y, b, sigma)
    wc = w[:, None]
    sf = s.float()
    ks = torch.exp(-(sf[:, None] - sf[None, :]) ** 2 / (2 * rho ** 2))
    return kl_rank(wc * (z @ z.T).float() + (1 - wc) * ks, wc * jac + (1 - wc) * kb, ok, tau, gamma, target)


def yoto_kl(zw: torch.Tensor, y: torch.Tensor, b: torch.Tensor, ok: torch.Tensor, w: torch.Tensor, tau: float,
            gamma: float, sigma: float, target: str = "softmax") -> torch.Tensor:
    """S15 baseline, loss-conditional training (YOTO, Dosovitskiy & Djolonga 2020): the embedding itself is conditioned
    on each anchor's trade-off w_i. zw [B, B, d]: row i holds every batch item embedded at w_i, so
    sim_ij = cos(z_i(w_i), z_j(w_i)), matched to the same target R_{w_i} as steer_kl."""
    jac, kb = relevance_parts(y, b, sigma)
    wc = w[:, None]
    ar = torch.arange(len(w), device=zw.device)
    sim = (zw * zw[ar, ar][:, None, :]).sum(-1)
    return kl_rank(sim, wc * jac + (1 - wc) * kb, ok, tau, gamma, target)


def diff_align(u: torch.Tensor, zt: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """Graph-of-Differences style alignment: pairwise differences of the region branch (u = W g) should point where the
    fine-tuned lesion embedding differences point: mean over allowed pairs of 1 - cos(u_i - u_j, sg(zt_i - zt_j))."""
    du = u.float()[:, None, :] - u.float()[None, :, :]
    dz = (zt.float()[:, None, :] - zt.float()[None, :, :]).detach()
    cos = F.cosine_similarity(du, dz, dim=-1, eps=1e-6)
    return (1 - cos)[ok].mean() if ok.any() else u.sum() * 0.0


def box_from_param(p: torch.Tensor) -> torch.Tensor:
    """(cx, cy, log w, log h) -> (x1, y1, x2, y2)."""
    w, h = p[:, 2].exp(), p[:, 3].exp()
    return torch.stack([p[:, 0] - w / 2, p[:, 1] - h / 2, p[:, 0] + w / 2, p[:, 1] + h / 2], 1)


def param_from_box(b: torch.Tensor) -> torch.Tensor:
    w = (b[:, 2] - b[:, 0]).clamp_min(1e-4)
    h = (b[:, 3] - b[:, 1]).clamp_min(1e-4)
    return torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, w.log(), h.log()], 1)


def giou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Generalised IoU of paired boxes [N, 4] (x1, y1, x2, y2)."""
    area_a = (a[:, 2] - a[:, 0]).clamp_min(0) * (a[:, 3] - a[:, 1]).clamp_min(0)
    area_b = (b[:, 2] - b[:, 0]).clamp_min(0) * (b[:, 3] - b[:, 1]).clamp_min(0)
    iw = (torch.minimum(a[:, 2], b[:, 2]) - torch.maximum(a[:, 0], b[:, 0])).clamp_min(0)
    ih = (torch.minimum(a[:, 3], b[:, 3]) - torch.maximum(a[:, 1], b[:, 1])).clamp_min(0)
    inter = iw * ih
    union = (area_a + area_b - inter).clamp_min(1e-8)
    cw = torch.maximum(a[:, 2], b[:, 2]) - torch.minimum(a[:, 0], b[:, 0])
    ch = torch.maximum(a[:, 3], b[:, 3]) - torch.minimum(a[:, 1], b[:, 1])
    hull = (cw * ch).clamp_min(1e-8)
    return inter / union - (hull - union) / hull


def loc_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Box regression inside the crop: smooth-L1 on (cx, cy, log w, log h) + (1 - GIoU)."""
    pred = pred.float()
    return F.smooth_l1_loss(pred, param_from_box(target), beta=0.1) + (1 - giou(box_from_param(pred), target)).mean()


def cumlink_nll(s: torch.Tensor, b: torch.Tensor, thr: torch.Tensor) -> torch.Tensor:
    """Cumulative-link (proportional odds) NLL: P(B <= k | s) = sigmoid(theta_k - s) for BI-RADS 3 | 4 | 5."""
    ok = torch.isfinite(b)
    if not ok.any():
        return s.sum() * 0.0
    k = (b[ok] - BIRADS_MIN).long()
    c = torch.sigmoid(thr[None, :] - s[ok].float()[:, None])
    cdf = torch.cat([torch.zeros_like(c[:, :1]), c, torch.ones_like(c[:, :1])], 1)
    p = cdf.gather(1, (k + 1)[:, None]) - cdf.gather(1, k[:, None])
    return -torch.log(p.clamp_min(1e-6)).mean()


def kl_rank(sim: torch.Tensor, r: torch.Tensor, ok: torch.Tensor, tau: float, gamma: float, target: str = "softmax") -> torch.Tensor:
    """KL(q || p) over allowed pairs, p_i = softmax_j(sim_ij / tau) (ListNet-style).

    target 'softmax': q_i = softmax_j(R_ij / tau), zero loss iff sim = R + row constant.
    target 'pow':     q_ij ~ R_ij^gamma (rows without relevant pairs are skipped).
    """
    s = sim.float() / tau
    s = s.masked_fill(~ok, NEG)
    logp = s - torch.logsumexp(s, 1, keepdim=True)
    if target == "softmax":
        rows = ok.any(1)
        q = torch.softmax((r.float() / tau).masked_fill(~ok, NEG), 1) * ok
    else:
        q = torch.where(ok, r.clamp_min(0) ** gamma, torch.zeros_like(r))
        rows = q.sum(1) > 0
    if not rows.any():
        return sim.sum() * 0.0
    q = q / q.sum(1, keepdim=True).clamp_min(1e-12)
    kl = (q * (torch.log(q.clamp_min(1e-12)) - logp)).sum(1)
    return kl[rows].mean()
