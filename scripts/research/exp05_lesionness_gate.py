"""EXP05: Lesionness-factorised retrieval and selective (abstaining) retrieval.

Relevance factorisation: P(rel | q, g) = P(same finding | q, g, both lesions) * P(g is a lesion).
In log space the second factor becomes an additive gallery prior, score = cos(q, g) + lambda*log p(g).
The semantic embedding (closed-set orthogonal head) is never trained on negatives.

Gates (all trained / fitted on the training split only, lambda chosen on validation):
  mlp_roi        MLP on the frozen ROI CLS feature
  mlp_roi_global MLP on ROI + own-view global (upper bound; can exploit image-level normality)
  linear_roi     logistic regression on the ROI feature
  knn_vote_roi   training-free memory bank: distance-weighted lesion vote among the k nearest
                 training ROIs (lesions + detector negatives)
  knn_dist_roi   deep-kNN (Sun et al., ICML 2022): similarity to the k-th nearest training lesion

Distractor families at test time (never used for training except DN-train):
  DN        YOLO26m proposals on No Finding images (detector-selected lesion mimics)
  rand_nf   random same-size patch from a No Finding image (easy negative)
  rand_les  random normal-tissue patch from a *lesion-containing* image (tests whether a gate
            simply detects abnormal images)

Selective retrieval: queries = test lesions + distractors; a query is answered only if its
lesionness exceeds a threshold. Risk = top-1 not relevant (distractor queries have no relevant
item, so answering them is always an error). Reports AURC and FPR at 95% lesion acceptance.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent))
from exp02_negative_study import auroc, train_gate  # noqa: E402
from featlib import RESEARCH_ROOT, evaluate_sim, write_json, write_rows  # noqa: E402
from heads import embed, train_head  # noqa: E402
from rcache import load_research  # noqa: E402


def knn_vote(q: torch.Tensor, bank: torch.Tensor, bank_y: torch.Tensor, k: int = 20, t: float = 0.05) -> torch.Tensor:
    sim = q @ bank.T
    val, idx = sim.topk(k, dim=1)
    w = torch.softmax(val / t, dim=1)
    p = (w * bank_y[idx]).sum(1).clamp(1e-4, 1 - 1e-4)
    return torch.log(p / (1 - p))


def knn_dist(q: torch.Tensor, lesion_bank: torch.Tensor, k: int = 5) -> torch.Tensor:
    return (q @ lesion_bank.T).topk(k, dim=1).values[:, -1]


def fit_linear(x: torch.Tensor, y: torch.Tensor, seed: int) -> torch.nn.Linear:
    torch.manual_seed(seed)
    lin = torch.nn.Linear(x.shape[1], 1)
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=200)
    pw = (y == 0).sum() / (y == 1).sum()

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(lin(x).squeeze(-1), y, pos_weight=pw) + 1e-3 * lin.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return lin.eval()


def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> dict[str, float]:
    order = np.argsort(-conf, kind="stable")
    c = correct[order].astype(float)
    n = len(c)
    risks = 1.0 - np.cumsum(c) / np.arange(1, n + 1)
    return {"aurc": float(risks.mean()), "risk_at_full": float(risks[-1])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--head-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=RESEARCH_ROOT / "exp05_lesionness_gate")
    args = parser.parse_args()
    rows, strata_rows = [], []
    lams = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0)
    for seed in args.seeds:
        data = load_research(seed, ("tight_224", "global_224", "self_rand_224"))
        tr, va, te = data["train"], data["val"], data["test"]
        L, A, R = "tight_224", "global_224", "self_rand_224"
        # --- gates (depend on encoder seed only) ---
        x_tr = torch.cat([tr["lesion"].feats[L], tr["dn"].feats[L]])
        y_tr = torch.cat([torch.ones(len(tr["lesion"].metas)), torch.zeros(len(tr["dn"].metas))])
        les_bank = tr["lesion"].feats[L]
        gates = {}
        mlp_roi = train_gate((tr["lesion"].feats[L], torch.zeros(len(tr["lesion"].metas), 1)), (tr["dn"].feats[L], torch.zeros(len(tr["dn"].metas), 1)),
                             (va["lesion"].feats[L], torch.zeros(len(va["lesion"].metas), 1)), (va["dn"].feats[L], torch.zeros(len(va["dn"].metas), 1)), seed)
        mlp_rg = train_gate((tr["lesion"].feats[L], tr["lesion"].feats[A]), (tr["dn"].feats[L], tr["dn"].feats[A]),
                            (va["lesion"].feats[L], va["lesion"].feats[A]), (va["dn"].feats[L], va["dn"].feats[A]), seed)
        lin = fit_linear(x_tr, y_tr, seed)

        def gate_scores(name: str, roi: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                if name == "mlp_roi":
                    return mlp_roi(roi, torch.zeros(len(roi), 1))
                if name == "mlp_roi_global":
                    return mlp_rg(roi, glob)
                if name == "linear_roi":
                    return lin(roi).squeeze(-1)
                if name == "knn_vote_roi":
                    return knn_vote(roi, x_tr, y_tr)
                if name == "knn_dist_roi":
                    return knn_dist(roi, les_bank)
            raise ValueError(name)

        gate_names = ["mlp_roi", "mlp_roi_global", "linear_roi", "knn_vote_roi", "knn_dist_roi"]
        # distractor families on test (random patches of *their own* images; rand_les from lesion images)
        fam = {
            "DN": (te["dn"].feats[L], te["dn"].feats[A], te["dn"].metas),
            "rand_nf": (te["dn"].feats[R], te["dn"].feats[A], te["dn"].metas),
            "rand_les": (te["lesion"].feats[R], te["lesion"].feats[A], te["lesion"].metas),
        }
        for gname in gate_names:
            s_les = gate_scores(gname, te["lesion"].feats[L], te["lesion"].feats[A])
            for fname, (fr, fg, _) in fam.items():
                s_d = gate_scores(gname, fr, fg)
                rows.append({"seed": seed, "kind": "gate_auroc", "gate": gname, "family": fname, "auroc": auroc(s_les.numpy(), s_d.numpy()),
                             "fpr_at_95": float((s_d.numpy() >= np.quantile(s_les.numpy(), 0.05)).mean())})
        # --- retrieval heads ---
        for hs in args.head_seeds:
            out = train_head("orthogonal", (tr["lesion"].feats[L], tr["lesion"].feats[A], tr["lesion"].targets),
                             (va["lesion"].feats[L], va["lesion"].feats[A], va["lesion"].metas),
                             (te["lesion"].feats[L], te["lesion"].feats[A], te["lesion"].metas), seed=seed * 1000 + hs, data_seed=42 + hs)
            h, dev = out.head.cuda(), torch.device("cuda")
            z = {}
            for sname, sp in (("val", va), ("test", te)):
                z[(sname, "lesion")] = embed(h, sp["lesion"].feats[L], sp["lesion"].feats[A], dev)[1]
                z[(sname, "DN")] = embed(h, sp["dn"].feats[L], sp["dn"].feats[A], dev)[1]
            z[("test", "rand_nf")] = embed(h, te["dn"].feats[R], te["dn"].feats[A], dev)[1]
            z[("test", "rand_les")] = embed(h, te["lesion"].feats[R], te["lesion"].feats[A], dev)[1]
            for gname, ptype in [("none", "none")] + [(g, p) for g in gate_names for p in ("soft", "clip", "hard")]:
                if gname == "knn_dist_roi" and ptype != "soft":
                    continue
                va_les_raw = gate_scores(gname, va["lesion"].feats[L], va["lesion"].feats[A]) if gname != "none" else None

                def to_prior(raw: torch.Tensor, lt: float) -> torch.Tensor:
                    if gname == "none":
                        return torch.zeros_like(raw)
                    if gname == "knn_dist_roi":
                        return lt * raw
                    if ptype == "soft":
                        return lt * F.logsigmoid(raw)
                    if ptype == "clip":
                        return lt * raw.clamp(max=0.0)
                    # hard: drop items below the lt-quantile of validation lesion scores
                    tau = torch.quantile(va_les_raw, lt)
                    return torch.where(raw >= tau, torch.zeros_like(raw), torch.full_like(raw, -1e3))

                grid = (0.0,) if gname == "none" else ((0.01, 0.02, 0.05, 0.1) if ptype == "hard" else lams + (5.0, 10.0))
                lam = grid[0]
                if len(grid) > 1:
                    vraw = torch.cat([va_les_raw, gate_scores(gname, va["dn"].feats[L], va["dn"].feats[A])])
                    vgal = torch.cat([z[("val", "lesion")], z[("val", "DN")]])
                    vmetas = va["lesion"].metas + [dict(m, finding_categories="") for m in va["dn"].metas]
                    neg = torch.zeros(len(vmetas), dtype=torch.bool); neg[len(va["lesion"].metas):] = True
                    best = -1
                    for lt in grid:
                        r = evaluate_sim(z[("val", "lesion")] @ vgal.T + to_prior(vraw, lt)[None, :], va["lesion"].metas, vmetas, gallery_negative_mask=neg)
                        s = 0.5 * r.metrics["map_at_10"] + 0.5 * r.metrics["macro_map_at_10"]
                        if s > best:
                            best, lam = s, lt
                les_prior = gate_scores(gname, te["lesion"].feats[L], te["lesion"].feats[A]) if gname != "none" else torch.zeros(len(te["lesion"].metas))
                rc_clean = evaluate_sim(z[("test", "lesion")] @ z[("test", "lesion")].T + to_prior(les_prior, lam)[None, :], te["lesion"].metas)
                rows.append({"seed": seed, "head_seed": hs, "kind": "retrieval", "gate": f"{gname}:{ptype}", "family": "clean", "lambda": lam,
                             "map_at_10": rc_clean.metrics["map_at_10"], "macro_map_at_10": rc_clean.metrics["macro_map_at_10"],
                             "precision_at_5": rc_clean.metrics["precision_at_5"], "recall_at_5": rc_clean.metrics["recall_at_5"]})
                for fname in ("DN", "rand_nf", "rand_les"):
                    fr, fg, fm = fam[fname]
                    d_prior = gate_scores(gname, fr, fg) if gname != "none" else torch.zeros(len(fm))
                    raw_all = torch.cat([les_prior, d_prior])
                    prior = to_prior(raw_all, lam)
                    gal = torch.cat([z[("test", "lesion")], z[("test", fname)]])
                    # distractor pseudo-records keep their source image identity (leakage rules still apply)
                    dmetas = [dict(m, bbox_id=f"{fname}:{m['bbox_id']}", finding_categories="") for m in fm]
                    gmetas = te["lesion"].metas + dmetas
                    neg = torch.zeros(len(gmetas), dtype=torch.bool); neg[len(te["lesion"].metas):] = True
                    sim = z[("test", "lesion")] @ gal.T + prior[None, :]
                    r = evaluate_sim(sim, te["lesion"].metas, gmetas, gallery_negative_mask=neg)
                    # selective retrieval: queries = lesions + distractors, gallery = lesions + distractors
                    qz = torch.cat([z[("test", "lesion")], z[("test", fname)]])
                    qmetas = te["lesion"].metas + dmetas
                    qsim = qz @ gal.T + prior[None, :]
                    res_all = evaluate_sim(qsim[: len(te["lesion"].metas)], te["lesion"].metas, gmetas)
                    correct = np.concatenate([np.nan_to_num(res_all.per_query["recall_at_1"], nan=0.0), np.zeros(len(dmetas))])
                    conf = raw_all.numpy() if gname != "none" else qsim.max(1).values.numpy()
                    rc = risk_coverage(conf, correct)
                    row = {"seed": seed, "head_seed": hs, "kind": "retrieval", "gate": f"{gname}:{ptype}", "family": fname, "lambda": lam,
                           "map_at_10": r.metrics["map_at_10"], "macro_map_at_10": r.metrics["macro_map_at_10"], "precision_at_5": r.metrics["precision_at_5"],
                           "recall_at_5": r.metrics["recall_at_5"], "neg_frac_at_5": r.metrics["neg_frac_at_5"], "neg_top1": r.metrics["neg_top1"],
                           "clean_at_5": r.metrics["clean_at_5"], "sel_aurc": rc["aurc"], "sel_risk_full": rc["risk_at_full"]}
                    for label, pc in r.per_class.items():
                        row[f"negfrac5_{label}"] = pc["neg_frac_at_5"]
                    rows.append(row)
                    if fname == "DN":
                        # contamination by detector-confidence tercile of the DN gallery item
                        confs = np.array([float(m.get("detector_confidence") or 0) for m in fm])
                        cuts = np.quantile(confs, [1 / 3, 2 / 3])
                        top5 = r.ranked[:, :5].numpy()
                        nl = len(te["lesion"].metas)
                        for b, (lo, hi) in enumerate(((-1, cuts[0]), (cuts[0], cuts[1]), (cuts[1], 2))):
                            members = set(nl + np.where((confs > lo) & (confs <= hi))[0])
                            frac = np.mean([np.isin(top5[i], list(members)).mean() for i in range(len(top5))])
                            strata_rows.append({"seed": seed, "head_seed": hs, "gate": f"{gname}:{ptype}", "conf_bin": b, "conf_lo": float(max(lo, 0)), "conf_hi": float(min(hi, 1)),
                                                "neg_frac_at_5_from_bin": float(frac)})
            print(f"seed={seed} hs={hs} done", flush=True)
    write_rows(args.out / "results.csv", rows)
    write_rows(args.out / "detector_conf_strata.csv", strata_rows)
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["kind"], r["gate"], r["family"])
        for k, v in r.items():
            if isinstance(v, float):
                agg[key][k].append(v)
    table = [{"kind": k[0], "gate": k[1], "family": k[2], **{m: f"{np.mean(v):.4f} +/- {np.std(v, ddof=1) if len(v) > 1 else 0:.4f}" for m, v in d.items()}} for k, d in agg.items()]
    write_rows(args.out / "summary.csv", table)
    for t in table:
        print({k: v for k, v in t.items() if k in ("kind", "gate", "family", "auroc", "fpr_at_95", "map_at_10", "neg_frac_at_5", "clean_at_5", "sel_aurc", "lambda")})
    write_json(args.out / "config.json", {k: str(v) for k, v in vars(args).items()})


if __name__ == "__main__":
    main()
