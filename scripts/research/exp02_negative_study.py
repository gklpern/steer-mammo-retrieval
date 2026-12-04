"""EXP02: How should Detector Negatives (DN) enter a lesion retrieval model?

Part A (diagnosis, closed-set model). Tests the hypothesis that DN are "in-between" samples on
which the lesion model is undecided. Under that hypothesis DN should have higher class-posterior
entropy and a smaller top-1/top-2 class-centroid margin than true lesions. The alternative
"lesion-mimic" hypothesis predicts confident, class-specific posteriors (mostly Mass/FA) and
high similarity to lesions of that class.

Part B (training). Same frozen encoder, same orthogonal local+global head, same recipe; only the
treatment of training DN changes:

- closed:          lesions only (promoted method)
- fifth_class:     DN as a fifth semantic class (earlier 3-class setup)
- background:      DN with an all-zero multi-label target ("none of the findings")
- inbetween:       DN with a 0.5 target on every finding (maximum-entropy "in-between" story)
- oe_softmax:      Outlier Exposure: cross-entropy of softmax(logits) to the uniform distribution
- objectosphere:   background target + feature-magnitude loss (lesions ||z|| >= xi, DN ||z|| -> 0);
                   retrieval score cos(q,g) * min(1, ||z_g||/xi)
- supcon_neg:      BCE + supervised contrastive term in which DN are negatives for every lesion anchor
- decoupled_gate:  closed-set head + separate lesion-vs-DN MLP; score cos + lambda*log p(lesion),
                   lambda chosen on the validation stress gallery

Evaluation on test: (1) clean lesion gallery, (2) lesion queries vs lesion+280 DN gallery,
(3) query abstention AUROC (lesion vs DN queries) of each method's lesionness score.
Checkpoint selection uses the clean validation score for every method.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent))
from featlib import (  # noqa: E402
    LABELS4,
    RESEARCH_ROOT,
    cluster_bootstrap_delta,
    evaluate_emb,
    evaluate_sim,
    fmt,
    set_seed,
    write_json,
    write_rows,
)
from heads import Head, embed, train_head  # noqa: E402
from rcache import load_research  # noqa: E402


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg) with ties counted half."""
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort().astype(float) + 1
    # average ranks for ties
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def entropy_bits(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-8, 1)
    return -(p * p.log2()).sum(-1)


class GateMLP(nn.Module):
    def __init__(self, d_local: int, d_aux: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_local + d_aux, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(self, local: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([local, aux], -1)).squeeze(-1)


def train_gate(tr_les, tr_dn, va_les, va_dn, seed: int, device: str = "cuda") -> GateMLP:
    set_seed(seed)
    dev = torch.device(device)
    x = torch.cat([tr_les[0], tr_dn[0]]); a = torch.cat([tr_les[1], tr_dn[1]])
    y = torch.cat([torch.ones(len(tr_les[0])), torch.zeros(len(tr_dn[0]))])
    gate = GateMLP(x.shape[1], a.shape[1]).to(dev)
    opt = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-3)
    pw = torch.tensor(float((y == 0).sum() / (y == 1).sum())).to(dev)
    best, best_state, stale = -1.0, None, 0
    gen = torch.Generator().manual_seed(seed)
    for _epoch in range(100):
        gate.train()
        perm = torch.randperm(len(y), generator=gen)
        for s in range(0, len(perm), 128):
            i = perm[s : s + 128]
            loss = F.binary_cross_entropy_with_logits(gate(x[i].to(dev), a[i].to(dev)), y[i].to(dev), pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
        gate.eval()
        with torch.no_grad():
            sp = gate(va_les[0].to(dev), va_les[1].to(dev)).cpu().numpy()
            sn = gate(va_dn[0].to(dev), va_dn[1].to(dev)).cpu().numpy()
        score = auroc(sp, sn)
        if score > best:
            best, best_state, stale = score, {k: v.clone() for k, v in gate.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= 10:
                break
    gate.load_state_dict(best_state)
    return gate.cpu().eval()


def make_extra_loss(mode: str, xi: float, supcon_w: float = 0.1, norm_w: float = 0.1):
    def extra(head: Head, logits, z, y, batch):
        if batch is None:
            return logits.new_tensor(0.0)
        nl, na = batch
        dev = logits.device
        nl, na = nl.to(dev), na.to(dev)
        raw = head.embed_raw(nl, na)
        zn = F.normalize(raw.float(), dim=-1)
        nlog = head.classifier(zn)
        if mode == "fifth_class":
            target = torch.zeros_like(nlog)
            target[:, -1] = 1.0
            return F.binary_cross_entropy_with_logits(nlog, target) * (len(nl) / max(len(logits), 1))
        if mode == "background":
            return F.binary_cross_entropy_with_logits(nlog, torch.zeros_like(nlog)) * (len(nl) / max(len(logits), 1))
        if mode == "inbetween":
            return F.binary_cross_entropy_with_logits(nlog, torch.full_like(nlog, 0.5)) * (len(nl) / max(len(logits), 1))
        if mode == "oe_softmax":
            return 0.5 * (-(F.log_softmax(nlog, -1)).mean(-1)).mean()
        if mode == "objectosphere":
            bg = F.binary_cross_entropy_with_logits(nlog, torch.zeros_like(nlog)) * (len(nl) / max(len(logits), 1))
            les_raw = head.embed_raw(head._cur_local, head._cur_aux)
            les_norm = les_raw.float().norm(dim=-1)
            neg_norm = raw.float().norm(dim=-1)
            return bg + norm_w * (F.relu(xi - les_norm).pow(2).mean() + neg_norm.pow(2).mean())
        if mode == "supcon_neg":
            # lesion anchors; positives share a finding; DN are extra negatives
            all_z = torch.cat([z, zn])
            sim = z @ all_z.T / 0.07
            n = len(z)
            eye = torch.zeros_like(sim, dtype=torch.bool)
            eye[:, :n] = torch.eye(n, dtype=torch.bool, device=dev)
            pos = torch.zeros_like(sim, dtype=torch.bool)
            pos[:, :n] = (y @ y.T) > 0
            pos &= ~eye
            valid = pos.any(1)
            sim = sim - sim.max(1, keepdim=True).values.detach()
            log_prob = sim - torch.log((torch.exp(sim) * (~eye)).sum(1, keepdim=True).clamp_min(1e-8))
            l = -(pos.float() * log_prob).sum(1) / pos.float().sum(1).clamp_min(1)
            return supcon_w * l[valid].mean()
        raise ValueError(mode)

    return extra


class NormHead(Head):
    """Head that remembers the current lesion batch so the objectosphere loss can use it."""

    def forward(self, local, aux):
        self._cur_local, self._cur_aux = local, aux
        return super().forward(local, aux)


@torch.inference_mode()
def raw_norm(head: Head, local: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
    head.eval()
    return head.embed_raw(local, aux).float().norm(dim=-1)


def stress_eval(q_emb, q_metas, g_emb, g_metas, n_dn: int, g_weight: torch.Tensor | None = None, gate_logp: torch.Tensor | None = None, lam: float = 0.0):
    sim = q_emb @ g_emb.T
    if g_weight is not None:
        sim = sim * g_weight[None, :]
    if gate_logp is not None:
        sim = sim + lam * gate_logp[None, :]
    neg_mask = torch.zeros(len(g_metas), dtype=torch.bool)
    neg_mask[len(g_metas) - n_dn :] = True
    return evaluate_sim(sim, q_metas, g_metas, gallery_negative_mask=neg_mask)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--head-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--variant", default="orthogonal", choices=["orthogonal", "local"])
    parser.add_argument("--modes", nargs="+", default=["closed", "fifth_class", "background", "inbetween", "oe_softmax", "objectosphere", "supcon_neg", "decoupled_gate"])
    parser.add_argument("--xi", type=float, default=10.0)
    parser.add_argument("--out", type=Path, default=RESEARCH_ROOT / "exp02_negative_study")
    args = parser.parse_args()
    args.out = args.out / args.variant
    rows, diag_rows, pq = [], [], {}
    for seed in args.seeds:
        data = load_research(seed)
        L, A = "tight_224", "global_224"
        tr, va, te = data["train"], data["val"], data["test"]
        n_tr_dn = len(tr["dn"].metas)
        print(f"seed={seed} lesions train/val/test={len(tr['lesion'].metas)}/{len(va['lesion'].metas)}/{len(te['lesion'].metas)} "
              f"DN={n_tr_dn}/{len(va['dn'].metas)}/{len(te['dn'].metas)}", flush=True)
        for hs in args.head_seeds:
            closed_head = None
            for mode in args.modes:
                n_out = 5 if mode == "fifth_class" else 4
                head = NormHead(args.variant, 384, 384, 384, n_out)
                ty = tr["lesion"].targets
                if n_out == 5:
                    ty = torch.cat([ty, torch.zeros(len(ty), 1)], 1)
                extra_loss, extra_batches = None, None
                if mode != "closed" and not mode.startswith("decoupled_gate"):
                    g = torch.Generator().manual_seed(seed * 100 + hs)
                    dn_l, dn_a = tr["dn"].feats[L], tr["dn"].feats[A]

                    def extra_batches(step, dn_l=dn_l, dn_a=dn_a, g=g):
                        idx = torch.randint(0, len(dn_l), (64,), generator=g)
                        return dn_l[idx], dn_a[idx]

                    extra_loss = make_extra_loss(mode, args.xi)
                if mode.startswith("decoupled_gate") and closed_head is not None:
                    out = closed_head
                else:
                    out = train_head(
                        args.variant,
                        (tr["lesion"].feats[L], tr["lesion"].feats[A], ty),
                        (va["lesion"].feats[L], va["lesion"].feats[A], va["lesion"].metas),
                        (te["lesion"].feats[L], te["lesion"].feats[A], te["lesion"].metas),
                        seed=seed * 1000 + hs, data_seed=42 + hs, head=head,
                        extra_loss=extra_loss, extra_batches=extra_batches,
                    )
                if mode == "closed":
                    closed_head = out
                h = out.head
                dev = torch.device("cuda")
                h = h.to(dev)
                # embeddings
                _, te_les_z = embed(h, te["lesion"].feats[L], te["lesion"].feats[A], dev)
                te_dn_logit, te_dn_z = embed(h, te["dn"].feats[L], te["dn"].feats[A], dev)
                te_les_logit, _ = embed(h, te["lesion"].feats[L], te["lesion"].feats[A], dev)
                _, va_les_z = embed(h, va["lesion"].feats[L], va["lesion"].feats[A], dev)
                _, va_dn_z = embed(h, va["dn"].feats[L], va["dn"].feats[A], dev)
                clean = out.test
                g_emb = torch.cat([te_les_z, te_dn_z]); g_metas = te["lesion"].metas + te["dn"].metas
                n_dn = len(te["dn"].metas)
                # lesionness scores and gallery weighting per mode
                les_score_les = les_score_dn = None
                g_weight, gate_logp, lam = None, None, 0.0
                if mode == "fifth_class":
                    les_score_les = -te_les_logit[:, -1].numpy(); les_score_dn = -te_dn_logit[:, -1].numpy()
                elif mode in ("background", "inbetween", "closed", "supcon_neg", "oe_softmax"):
                    les_score_les = torch.sigmoid(te_les_logit[:, :4]).max(1).values.numpy()
                    les_score_dn = torch.sigmoid(te_dn_logit[:, :4]).max(1).values.numpy()
                    if mode == "inbetween":  # distance from the 0.5 "in-between" target
                        les_score_les = (torch.sigmoid(te_les_logit) - 0.5).abs().max(1).values.numpy()
                        les_score_dn = (torch.sigmoid(te_dn_logit) - 0.5).abs().max(1).values.numpy()
                    if mode == "oe_softmax":
                        les_score_les = torch.softmax(te_les_logit, -1).max(1).values.numpy()
                        les_score_dn = torch.softmax(te_dn_logit, -1).max(1).values.numpy()
                elif mode == "objectosphere":
                    nl = raw_norm(h, te["lesion"].feats[L].to(dev), te["lesion"].feats[A].to(dev)).cpu()
                    nd = raw_norm(h, te["dn"].feats[L].to(dev), te["dn"].feats[A].to(dev)).cpu()
                    les_score_les, les_score_dn = nl.numpy(), nd.numpy()
                    g_weight = torch.cat([nl, nd]).div(args.xi).clamp(max=1.0)
                elif mode.startswith("decoupled_gate"):
                    # decoupled_gate: ROI+global; _local: ROI only; _global: full image only
                    def gin(split, kind):
                        loc, glo = split[kind].feats[L], split[kind].feats[A]
                        if mode.endswith("_local"):
                            glo = torch.zeros_like(glo)
                        if mode.endswith("_global"):
                            loc = torch.zeros_like(loc)
                        return loc, glo
                    gate = train_gate(gin(tr, "lesion"), gin(tr, "dn"), gin(va, "lesion"), gin(va, "dn"), seed * 10 + hs)
                    with torch.no_grad():
                        gl = gate(*gin(te, "lesion")); gd = gate(*gin(te, "dn"))
                        vgl = gate(*gin(va, "lesion")); vgd = gate(*gin(va, "dn"))
                    les_score_les, les_score_dn = gl.numpy(), gd.numpy()
                    gate_logp = F.logsigmoid(torch.cat([gl, gd]))
                    # choose lambda on validation stress gallery (clean selection score)
                    vg_emb = torch.cat([va_les_z, va_dn_z]); vg_metas = va["lesion"].metas + va["dn"].metas
                    best_l, best_s = 0.0, -1
                    for lam_try in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
                        r = stress_eval(va_les_z, va["lesion"].metas, vg_emb, vg_metas, len(va["dn"].metas),
                                        gate_logp=F.logsigmoid(torch.cat([vgl, vgd])), lam=lam_try)
                        s = 0.5 * r.metrics["map_at_10"] + 0.5 * r.metrics["macro_map_at_10"]
                        if s > best_s:
                            best_s, best_l = s, lam_try
                    lam = best_l
                stress = stress_eval(te_les_z, te["lesion"].metas, g_emb, g_metas, n_dn, g_weight, gate_logp, lam)
                row = {"seed": seed, "head_seed": hs, "mode": mode, "best_epoch": out.best_epoch, "gate_lambda": lam}
                for k in ("recall_at_1", "recall_at_5", "precision_at_5", "map_at_10", "macro_map_at_10", "birads_top1"):
                    row[f"clean_{k}"] = clean.metrics[k]
                for k in ("recall_at_5", "precision_at_5", "map_at_10", "macro_map_at_10", "neg_top1", "neg_frac_at_5", "clean_at_5"):
                    row[f"stress_{k}"] = stress.metrics[k]
                row["abstain_auroc"] = auroc(les_score_les, les_score_dn) if les_score_les is not None else float("nan")
                for label, pc in stress.per_class.items():
                    row[f"stress_negfrac5_{label}"] = pc["neg_frac_at_5"]
                rows.append(row)
                pq[(seed, hs, mode)] = (clean.per_query, stress.per_query)
                print(f"seed={seed} hs={hs} {mode:14s} clean[{fmt(clean.metrics)}] stress mAP={stress.metrics['map_at_10']:.4f} "
                      f"negfrac5={stress.metrics['neg_frac_at_5']:.3f} AUROC={row['abstain_auroc']:.3f}", flush=True)
                # Part A diagnosis on the closed-set model
                if mode == "closed":
                    p_les = torch.sigmoid(te_les_logit); p_dn = torch.sigmoid(te_dn_logit)
                    q_les = p_les / p_les.sum(1, keepdim=True); q_dn = p_dn / p_dn.sum(1, keepdim=True)
                    tr_z = embed(h, tr["lesion"].feats[L], tr["lesion"].feats[A], dev)[1]
                    ty4 = tr["lesion"].targets
                    cent = F.normalize((ty4.T @ tr_z) / ty4.sum(0)[:, None], dim=-1)
                    cs_les = te_les_z @ cent.T; cs_dn = te_dn_z @ cent.T
                    top2_les = cs_les.topk(2, 1).values; top2_dn = cs_dn.topk(2, 1).values
                    maxsim_les = (te_les_z @ te_les_z.T).fill_diagonal_(-1).max(1).values
                    maxsim_dn = (te_dn_z @ te_les_z.T).max(1).values
                    # k-occurrence in lesion queries' top-10 of the stress gallery
                    kocc = torch.zeros(len(g_metas))
                    for i in stress.ranked.flatten().tolist():
                        kocc[i] += 1
                    dn_arg = p_dn.argmax(1)
                    diag = {
                        "seed": seed, "head_seed": hs,
                        "maxprob_lesion": p_les.max(1).values.mean().item(), "maxprob_dn": p_dn.max(1).values.mean().item(),
                        "norm_entropy_lesion": (entropy_bits(q_les) / 2).mean().item(), "norm_entropy_dn": (entropy_bits(q_dn) / 2).mean().item(),
                        "centroid_margin_lesion": (top2_les[:, 0] - top2_les[:, 1]).mean().item(),
                        "centroid_margin_dn": (top2_dn[:, 0] - top2_dn[:, 1]).mean().item(),
                        "auroc_margin_lesion_vs_dn": auroc((top2_les[:, 0] - top2_les[:, 1]).numpy(), (top2_dn[:, 0] - top2_dn[:, 1]).numpy()),
                        "auroc_entropy_dn_vs_lesion": auroc((entropy_bits(q_dn)).numpy(), (entropy_bits(q_les)).numpy()),
                        "maxsim_to_lesion_lesion": maxsim_les.mean().item(), "maxsim_to_lesion_dn": maxsim_dn.mean().item(),
                        "kocc10_lesion_items": kocc[: len(te_les_z)].mean().item(), "kocc10_dn_items": kocc[len(te_les_z):].mean().item(),
                    }
                    for c, label in enumerate(LABELS4):
                        diag[f"dn_argmax_frac_{label}"] = (dn_arg == c).float().mean().item()
                    diag_rows.append(diag)
                    print("  DIAG", {k: round(v, 4) if isinstance(v, float) else v for k, v in diag.items()}, flush=True)
    write_rows(args.out / "results.csv", rows)
    write_rows(args.out / "diagnosis_closed_set.csv", diag_rows)
    # aggregate
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k, v in r.items():
            if k not in ("seed", "head_seed", "mode"):
                agg[r["mode"]][k].append(v)
    table = []
    for mode in args.modes:
        t = {"mode": mode}
        for k, v in agg[mode].items():
            t[k] = f"{np.nanmean(v):.4f} +/- {np.nanstd(v, ddof=1):.4f}"
        table.append(t)
    write_rows(args.out / "summary_mean_std.csv", table)
    # paired bootstrap vs closed (per-query metrics averaged over head seeds)
    comps = []
    for seed in args.seeds:
        metas = load_research(seed)["test"]["lesion"].metas
        patients = [str(m["patient_id"]) for m in metas]
        def avg(mode, which, key):
            return np.mean([pq[(seed, hs, mode)][which][key] for hs in args.head_seeds], axis=0)
        for mode in args.modes:
            if mode == "closed":
                continue
            for which, key in ((0, "ap_at_10"), (1, "ap_at_10"), (1, "neg_frac_at_5")):
                d = cluster_bootstrap_delta(avg("closed", which, key), avg(mode, which, key), patients, iters=5000)
                comps.append({"seed": seed, "mode": mode, "gallery": ["clean", "stress"][which], "metric": key, **d})
    write_rows(args.out / "paired_vs_closed.csv", comps)
    write_json(args.out / "config.json", {k: str(v) for k, v in vars(args).items()})
    for t in table:
        print(t)


if __name__ == "__main__":
    main()
