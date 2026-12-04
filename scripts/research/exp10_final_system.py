"""EXP10: Final system tables (clean + open-set) with replicated committees.

Systems
  FT-ROI        fine-tuned DINOv2-S, learned ROI projection (3 encoders x 3 heads, per-run metrics)
  FT-ORTHO      fine-tuned DINOv2-S, ROI + own-view global orthogonal fusion (previously promoted)
  COMMITTEE     9 frozen foundation backbones x 3 orthogonal heads, mean cosine (3 replicates with
                disjoint head seeds)
  COMMITTEE-ROI same, ROI-only heads
Open set: + lesionness gate = z-scored mean of per-backbone ROI-only MLP gates trained on train
Detector Negatives; score = cos + lambda * log sigmoid(gate); lambda chosen on validation
(constrained: clean validation selection score may drop by at most 0.01).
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
from exp02_negative_study import auroc  # noqa: E402
from exp05_lesionness_gate import risk_coverage  # noqa: E402
from exp05_lesionness_gate import fit_linear  # noqa: E402
from exp07_gate_scaling import train_mlp  # noqa: E402
from featlib import (RESEARCH_ROOT, cluster_bootstrap_delta, evaluate_sim, label_matrix, macro_bootstrap_delta,  # noqa: E402
                     read_csv, selection_score, write_json, write_rows)
from heads import embed, train_head  # noqa: E402
from rcache import CACHE, load_records  # noqa: E402

FROZEN = ["dinov2_s", "dinov2_s_reg", "dinov2_b", "dinov2_l", "dinov3_s", "dinov3_splus", "dinov3_b", "dinov3_l", "rad_dino"]
LAMS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def feats_all(name: str) -> dict[str, torch.Tensor]:
    out = {}
    for arr in ("tight_224", "global_224", "self_rand_224"):
        if name.startswith("ft"):
            p = torch.load(CACHE / f"emb_lesion4_seed{name[2:]}" / f"{arr}.pt", weights_only=False)
            out[arr] = F.normalize(p["embeddings"].float(), dim=-1)
        else:
            p = torch.load(CACHE / f"emb_frozen_{name}" / f"{arr}.pt", weights_only=False)
            out[arr] = F.normalize(torch.cat([F.normalize(p["embeddings"].float(), dim=-1), F.normalize(p["patchmean"].float(), dim=-1)], 1), dim=-1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--gate", choices=["mlp_dn45", "linear_dn45pool"], default="mlp_dn45")
    parser.add_argument("--with-balanced", action="store_true", help="add COMMITTEE-BAL (class-balanced head sampling)")
    parser.add_argument("--gate-norm", choices=["global", "class_conditional"], default="global")
    parser.add_argument("--systems", nargs="+", default=None, help="restrict evaluated systems")
    parser.add_argument("--out", type=Path, default=RESEARCH_ROOT / "exp10_final_system")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    recs = load_records()
    ix = {(s, k): [i for i, r in enumerate(recs) if r["split"] == s and r["kind"] == k] for s in ("train", "val", "test") for k in ("lesion", "detector_negative")}
    M = {s: [recs[i] for i in ix[(s, "lesion")]] for s in ("train", "val", "test")}
    DNM = {s: [dict(recs[i], finding_categories="") for i in ix[(s, "detector_negative")]] for s in ("train", "val", "test")}
    y_tr = label_matrix(M["train"])
    dev = torch.device("cuda")
    F_all = {b: feats_all(b) for b in FROZEN + ["ft42", "ft123", "ft2026"]}

    def split_feat(b, arr, s, kind="lesion"):
        return F_all[b][arr][ix[(s, kind)]]

    # ---- member embeddings -------------------------------------------------------------------
    # emb[(system_member_key)] = dict(split_kind -> z)
    def train_member(b, variant, seed, sampler="shuffle"):
        out = train_head(variant, (split_feat(b, "tight_224", "train"), split_feat(b, "global_224", "train"), y_tr),
                         (split_feat(b, "tight_224", "val"), split_feat(b, "global_224", "val"), M["val"]), None, seed=seed, data_seed=42 + seed % 97,
                         sampler=sampler)
        h = out.head.to(dev)
        z = {}
        def put(key, roi, glob):
            lg, zz = embed(h, roi, glob, dev)
            z[key] = zz
            z[("logit",) + key] = lg
        for s in ("val", "test"):
            put((s, "lesion"), split_feat(b, "tight_224", s), split_feat(b, "global_224", s))
            put((s, "DN"), split_feat(b, "tight_224", s, "detector_negative"), split_feat(b, "global_224", s, "detector_negative"))
        put(("test", "RAND_NF"), split_feat(b, "self_rand_224", "test", "detector_negative"), split_feat(b, "global_224", "test", "detector_negative"))
        put(("test", "RAND_LES"), split_feat(b, "self_rand_224", "test"), split_feat(b, "global_224", "test"))
        return z

    systems: dict[str, list[list[dict]]] = defaultdict(list)  # system -> list of runs; run = list of member z-dicts
    for enc in ("ft42", "ft123", "ft2026"):
        for hs in range(3):
            systems["FT-ROI"].append([train_member(enc, "local", 100 * hs + int(enc[2:]) % 7)])
            systems["FT-ORTHO"].append([train_member(enc, "orthogonal", 100 * hs + int(enc[2:]) % 7)])
        print(f"{enc} done", flush=True)
    for rep in range(args.replicates):
        for variant, name in (("orthogonal", "COMMITTEE"), ("local", "COMMITTEE-ROI")):
            run = []
            for b in FROZEN:
                for hs in range(3):
                    run.append(train_member(b, variant, 5000 + 100 * rep + 10 * hs + FROZEN.index(b)))
            systems[name].append(run)
        if args.with_balanced:
            systems["COMMITTEE-BAL"].append([train_member(b, "orthogonal", 5000 + 100 * rep + 10 * hs + FROZEN.index(b), "balanced")
                                             for b in FROZEN for hs in range(3)])
        print(f"committee replicate {rep} done", flush=True)

    # ---- lesionness gate (ROI only, ensemble over frozen backbones) --------------------------
    def zs(x, ref):
        return (x - ref.mean()) / ref.std()

    gate_scores = defaultdict(list)
    pool_recs = [dict(r) for r in read_csv(CACHE / "negpool" / "records.csv")] if args.gate == "linear_dn45pool" else []
    pool_train = [i for i, r in enumerate(pool_recs) if r["split"] == "train"]
    for b in FROZEN:
        if args.gate == "mlp_dn45":
            g = train_mlp(split_feat(b, "tight_224", "train"), split_feat(b, "tight_224", "train", "detector_negative"),
                          split_feat(b, "tight_224", "val"), split_feat(b, "tight_224", "val", "detector_negative"), seed=FROZEN.index(b))
        else:
            pp = torch.load(CACHE / "negpool" / f"emb_frozen_{b}" / "tight_224.pt", weights_only=False)
            pf = F.normalize(torch.cat([F.normalize(pp["embeddings"].float(), dim=-1), F.normalize(pp["patchmean"].float(), dim=-1)], 1), dim=-1)[pool_train]
            x_pos = split_feat(b, "tight_224", "train")
            x_neg = torch.cat([split_feat(b, "tight_224", "train", "detector_negative"), pf])
            lin = fit_linear(torch.cat([x_pos, x_neg]), torch.cat([torch.ones(len(x_pos)), torch.zeros(len(x_neg))]), FROZEN.index(b))
            g = (lambda m: (lambda f: m(f).squeeze(-1).detach()))(lin)
        ref = g(split_feat(b, "tight_224", "train"))
        gate_scores[("train", "lesion")].append(zs(ref, ref))
        gate_scores[("val", "lesion")].append(zs(g(split_feat(b, "tight_224", "val")), ref))
        gate_scores[("val", "DN")].append(zs(g(split_feat(b, "tight_224", "val", "detector_negative")), ref))
        gate_scores[("test", "lesion")].append(zs(g(split_feat(b, "tight_224", "test")), ref))
        gate_scores[("test", "DN")].append(zs(g(split_feat(b, "tight_224", "test", "detector_negative")), ref))
        gate_scores[("test", "RAND_NF")].append(zs(g(split_feat(b, "self_rand_224", "test", "detector_negative")), ref))
        gate_scores[("test", "RAND_LES")].append(zs(g(split_feat(b, "self_rand_224", "test")), ref))
    G = {k: torch.stack(v).mean(0) for k, v in gate_scores.items()}
    rows = []
    for fam in ("DN", "RAND_NF", "RAND_LES"):
        rows.append({"table": "gate", "family": fam, "auroc": auroc(G[("test", "lesion")].numpy(), G[("test", fam)].numpy()),
                     "fpr_at_95": float((G[("test", fam)] >= torch.quantile(G[("test", "lesion")], 0.05)).float().mean())})
    print(rows, flush=True)

    # class-conditional calibration statistics from training lesions (first true label)
    ytr_c = y_tr.argmax(1)
    g_tr = G[("train", "lesion")]
    mu_c = torch.stack([g_tr[y_tr[:, c] > 0].mean() for c in range(4)])
    sd_c = torch.stack([g_tr[y_tr[:, c] > 0].std() for c in range(4)])

    def raw_prior(run, split, fam):
        g = G[(split, fam)]
        if args.gate_norm == "global":
            return g
        pred = torch.stack([torch.sigmoid(z[("logit", split, fam)]) for z in run]).mean(0).argmax(1)
        return (g - mu_c[pred]) / sd_c[pred]

    # ---- evaluation --------------------------------------------------------------------------
    def msim(run, s, qkind, gkinds):
        sims = []
        for z in run:
            q = z[(s, qkind)]
            g = torch.cat([z[(s, k)] for k in gkinds])
            sims.append(q @ g.T)
        return torch.stack(sims).mean(0)

    def gallery_metas(s, fams):
        metas = list(M[s])
        for f in fams:
            src = DNM[s] if f in ("DN", "RAND_NF") else [dict(m, finding_categories="") for m in M[s]]
            metas += [dict(m, bbox_id=f"{f}:{m['bbox_id']}") for m in src]
        return metas

    te_pat = [str(m["patient_id"]) for m in M["test"]]
    per_query = defaultdict(list)
    for sysname, runs in systems.items():
        if args.systems and sysname not in args.systems:
            continue
        for gated in (False, True):
            for ri, run in enumerate(runs):
                # lambda selection on validation
                lam = 0.0
                if gated:
                    vs_clean = msim(run, "val", "lesion", ["lesion"])
                    vs_dn = msim(run, "val", "lesion", ["lesion", "DN"])
                    vprior = F.logsigmoid(torch.cat([raw_prior(run, "val", "lesion"), raw_prior(run, "val", "DN")]))
                    vm = gallery_metas("val", ["DN"])
                    vneg = torch.zeros(len(vm), dtype=torch.bool); vneg[len(M["val"]):] = True
                    nv = len(M["val"])
                    base = None
                    cands = []
                    for lt in LAMS:
                        sc = selection_score(evaluate_sim(vs_clean + lt * vprior[:nv][None, :], M["val"]))
                        ss = selection_score(evaluate_sim(vs_dn + lt * vprior[None, :], M["val"], vm, gallery_negative_mask=vneg))
                        base = sc if base is None else base
                        cands.append((lt, sc, ss))
                    lam = max([c for c in cands if c[1] >= base - 0.01], key=lambda c: c[2])[0]
                row = {"table": "system", "system": sysname + ("+GATE" if gated else ""), "run": ri, "lambda": lam}
                prior_les = F.logsigmoid(raw_prior(run, "test", "lesion")) if gated else torch.zeros(len(M["test"]))
                rc = evaluate_sim(msim(run, "test", "lesion", ["lesion"]) + lam * prior_les[None, :], M["test"])
                rx = evaluate_sim(msim(run, "test", "lesion", ["lesion"]) + lam * prior_les[None, :], M["test"], positive_mode="exact_label")
                for k in ("recall_at_1", "recall_at_5", "recall_at_10", "precision_at_5", "precision_at_10", "map_at_10", "macro_map_at_10",
                          "macro_precision_at_5", "birads_top1", "birads_p5"):
                    row[f"clean_{k}"] = rc.metrics[k]
                row["exact_map_at_10"] = rx.metrics["map_at_10"]; row["exact_macro_map_at_10"] = rx.metrics["macro_map_at_10"]
                for lab, pc in rc.per_class.items():
                    row[f"clean_ap10_{lab}"] = pc["map_at_10"]; row[f"clean_r5_{lab}"] = pc["recall_at_5"]
                per_query[(row["system"], "clean")].append(rc.per_query["ap_at_10"])
                for fams, tag in ((["DN"], "DN"), (["RAND_LES"], "RAND_LES"), (["DN", "RAND_NF", "RAND_LES"], "MIXED")):
                    gm = gallery_metas("test", fams)
                    neg = torch.zeros(len(gm), dtype=torch.bool); neg[len(M["test"]):] = True
                    prior = torch.cat([raw_prior(run, "test", "lesion")] + [raw_prior(run, "test", f) for f in fams])
                    prior = F.logsigmoid(prior) if gated else torch.zeros(len(gm))
                    r = evaluate_sim(msim(run, "test", "lesion", ["lesion"] + fams) + lam * prior[None, :], M["test"], gm, gallery_negative_mask=neg)
                    for k in ("map_at_10", "macro_map_at_10", "precision_at_5", "recall_at_5", "neg_frac_at_5", "neg_top1", "clean_at_5"):
                        row[f"{tag}_{k}"] = r.metrics[k]
                    for lab, pc in r.per_class.items():
                        row[f"{tag}_ap10_{lab}"] = pc["map_at_10"]; row[f"{tag}_negfrac5_{lab}"] = pc["neg_frac_at_5"]
                    per_query[(row["system"], tag)].append(r.per_query["ap_at_10"])
                    if tag == "MIXED":
                        # selective retrieval: distractors also issued as queries
                        qsim = []
                        for z in run:
                            qz = torch.cat([z[("test", k)] for k in ["lesion"] + fams])
                            gz = torch.cat([z[("test", k)] for k in ["lesion"] + fams])
                            qsim.append(qz @ gz.T)
                        qsim = torch.stack(qsim).mean(0) + lam * prior[None, :]
                        rq = evaluate_sim(qsim[: len(M["test"])], M["test"], gm)
                        correct = np.concatenate([np.nan_to_num(rq.per_query["recall_at_1"], nan=0.0), np.zeros(len(gm) - len(M["test"]))])
                        conf = prior.numpy() if gated else qsim.max(1).values.numpy()
                        row["selective_aurc"] = risk_coverage(conf, correct)["aurc"]
                rows.append(row)
            print(f"{row['system']}: clean mAP={np.mean([r['clean_map_at_10'] for r in rows if r.get('system') == row['system']]):.4f}", flush=True)
    # paired bootstrap vs FT-ORTHO (per-query AP averaged over runs)
    for tag in ("clean", "DN", "RAND_LES", "MIXED"):
        ref = np.mean(per_query[("FT-ORTHO", tag)], axis=0)
        for sysname in sorted({k[0] for k in per_query}):
            if sysname == "FT-ORTHO":
                continue
            cur = np.mean(per_query[(sysname, tag)], axis=0)
            d = cluster_bootstrap_delta(ref, cur, te_pat, iters=10000)
            dm = macro_bootstrap_delta(ref, cur, M["test"], iters=3000)
            rows.append({"table": "bootstrap_vs_FT-ORTHO", "system": sysname, "gallery": tag, "d_map": d["delta"], "ci_low": d["ci_low"], "ci_high": d["ci_high"],
                         "p": d["p"], "d_macro": dm["delta"], "macro_ci_low": dm["ci_low"], "macro_ci_high": dm["ci_high"], "p_macro": dm["p"]})
    torch.save({f"{k[0]}|{k[1]}": np.stack(v) for k, v in per_query.items()}, args.out / "per_query_ap10.pt")
    write_json(args.out / "gate_scores_test.json", {k[1]: G[k].tolist() for k in G if k[0] == "test"})
    write_rows(args.out / "results.csv", rows)
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["table"] == "system":
            for k, v in r.items():
                if isinstance(v, float):
                    agg[r["system"]][k].append(v)
    table = [{"system": s, **{k: f"{np.mean(v):.4f} +/- {np.std(v, ddof=1) if len(v) > 1 else 0:.4f}" for k, v in d.items()}} for s, d in agg.items()]
    write_rows(args.out / "summary.csv", table)
    write_json(args.out / "config.json", {k: str(v) for k, v in vars(args).items()})
    for r in rows:
        if r["table"] == "bootstrap_vs_FT-ORTHO":
            print(r, flush=True)


if __name__ == "__main__":
    main()
