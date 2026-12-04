"""EXP07: Does the lesionness gate improve with more / more diverse negatives, and what does it cost?

Gate training negatives (train split only):
  G1 dn45            detector proposals conf >= 0.45 on No Finding images (current, n=907)
  G2 dn45+pool       + proposals 0.10 <= conf < 0.45 (<=3 per image)
  G3 dn45+pool+rand  + random in-breast patches from No Finding images and from lesion images
  G4 dn45+randles    + random normal-tissue patches from lesion images only
Test distractor families: DN45, POOL (0.10-0.45), RAND_NF, RAND_LES, MIXED (DN45+RAND_NF+RAND_LES).

Retrieval: closed-set orthogonal head (never sees negatives); score = cos + lambda*log sigmoid(gate).
lambda is chosen on validation as the largest stress gain subject to a clean-validation loss
<= 0.01 (selection score), i.e. "do not hurt the curated archive". The full lambda sweep is saved
for Pareto plots (clean vs stress).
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
from exp02_negative_study import GateMLP, auroc  # noqa: E402
from exp05_lesionness_gate import fit_linear  # noqa: E402
from featlib import RESEARCH_ROOT, evaluate_sim, read_csv, set_seed, write_json, write_rows  # noqa: E402
from heads import embed, train_head  # noqa: E402
from rcache import CACHE, load_research  # noqa: E402

LAMS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)


def train_mlp(x_pos, x_neg, v_pos, v_neg, seed, epochs=100):
    set_seed(seed)
    dev = torch.device("cuda")
    x = torch.cat([x_pos, x_neg]); y = torch.cat([torch.ones(len(x_pos)), torch.zeros(len(x_neg))])
    g = GateMLP(x.shape[1], 1).to(dev)
    opt = torch.optim.AdamW(g.parameters(), lr=1e-3, weight_decay=1e-3)
    pw = torch.tensor(float(len(x_neg) / len(x_pos))).to(dev)
    gen = torch.Generator().manual_seed(seed)
    zero = torch.zeros(1, 1, device=dev)
    best, state, stale = -1, None, 0
    for _ in range(epochs):
        g.train()
        perm = torch.randperm(len(y), generator=gen)
        for s in range(0, len(perm), 256):
            i = perm[s : s + 256]
            xb = x[i].to(dev)
            loss = F.binary_cross_entropy_with_logits(g(xb, zero.expand(len(xb), 1)), y[i].to(dev), pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
        g.eval()
        with torch.no_grad():
            sp = g(v_pos.to(dev), zero.expand(len(v_pos), 1)).cpu().numpy(); sn = g(v_neg.to(dev), zero.expand(len(v_neg), 1)).cpu().numpy()
        a = auroc(sp, sn)
        if a > best:
            best, state, stale = a, {k: v.clone() for k, v in g.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= 10:
                break
    g.load_state_dict(state)
    g = g.cpu().eval()
    return lambda f: g(f, torch.zeros(len(f), 1)).detach()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--head-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=RESEARCH_ROOT / "exp07_gate_scaling")
    args = parser.parse_args()
    pool_recs = [dict(r) for r in read_csv(CACHE / "negpool" / "records.csv")]
    rows, sweep = [], []
    for seed in args.seeds:
        data = load_research(seed, ("tight_224", "global_224", "self_rand_224"))
        pool_emb = F.normalize(torch.load(CACHE / "negpool" / f"emb_lesion4_seed{seed}" / "tight_224.pt", weights_only=False)["embeddings"].float(), dim=-1)
        L, A, R = "tight_224", "global_224", "self_rand_224"
        feats = {}
        for sp in ("train", "val", "test"):
            d = data[sp]
            pidx = [i for i, r in enumerate(pool_recs) if r["split"] == sp]
            feats[sp] = {
                "lesion": d["lesion"].feats[L], "DN45": d["dn"].feats[L], "POOL": pool_emb[pidx],
                "RAND_NF": d["dn"].feats[R], "RAND_LES": d["lesion"].feats[R],
            }
            feats[sp]["_pool_metas"] = [pool_recs[i] for i in pidx]
        configs = {
            "G1_dn45": ["DN45"],
            "G2_dn45+pool": ["DN45", "POOL"],
            "G3_dn45+pool+rand": ["DN45", "POOL", "RAND_NF", "RAND_LES"],
            "G4_dn45+randles": ["DN45", "RAND_LES"],
        }
        gates = {}
        for cname, negs in configs.items():
            xn = torch.cat([feats["train"][n] for n in negs]); vn = torch.cat([feats["val"][n] for n in negs])
            gates[(cname, "linear")] = (lambda lin: (lambda f: lin(f).squeeze(-1).detach()))(fit_linear(torch.cat([feats["train"]["lesion"], xn]),
                                        torch.cat([torch.ones(len(feats["train"]["lesion"])), torch.zeros(len(xn))]), seed))
            gates[(cname, "mlp")] = train_mlp(feats["train"]["lesion"], xn, feats["val"]["lesion"], vn, seed)
        for (cname, gtype), gate in gates.items():
            sl = gate(feats["test"]["lesion"]).numpy()
            for fam in ("DN45", "POOL", "RAND_NF", "RAND_LES"):
                sd = gate(feats["test"][fam]).numpy()
                rows.append({"seed": seed, "kind": "auroc", "config": cname, "gate": gtype, "family": fam, "auroc": auroc(sl, sd),
                             "fpr_at_95": float((sd >= np.quantile(sl, 0.05)).mean())})
            print(f"seed={seed} {cname:20s} {gtype:6s} " + " ".join(f"{r['family']}={r['auroc']:.3f}" for r in rows[-4:]), flush=True)
        # retrieval with a closed-set head
        te, va, tr = data["test"], data["val"], data["train"]
        fam_meta = {
            "DN45": (lambda m: m)(te["dn"].metas), "RAND_NF": te["dn"].metas, "RAND_LES": te["lesion"].metas,
        }
        for hs in args.head_seeds:
            out = train_head("orthogonal", (tr["lesion"].feats[L], tr["lesion"].feats[A], tr["lesion"].targets),
                             (va["lesion"].feats[L], va["lesion"].feats[A], va["lesion"].metas),
                             (te["lesion"].feats[L], te["lesion"].feats[A], te["lesion"].metas), seed=seed * 1000 + hs, data_seed=42 + hs)
            dev = torch.device("cuda")
            h = out.head.to(dev)
            z = {
                ("val", "lesion"): embed(h, va["lesion"].feats[L], va["lesion"].feats[A], dev)[1],
                ("val", "DN45"): embed(h, va["dn"].feats[L], va["dn"].feats[A], dev)[1],
                ("test", "lesion"): embed(h, te["lesion"].feats[L], te["lesion"].feats[A], dev)[1],
                ("test", "DN45"): embed(h, te["dn"].feats[L], te["dn"].feats[A], dev)[1],
                ("test", "RAND_NF"): embed(h, te["dn"].feats[R], te["dn"].feats[A], dev)[1],
                ("test", "RAND_LES"): embed(h, te["lesion"].feats[R], te["lesion"].feats[A], dev)[1],
            }
            nl = len(te["lesion"].metas)

            def gallery(split, fams):
                zs = [z[(split, "lesion")]]
                metas = list((va if split == "val" else te)["lesion"].metas)
                raw_feats = [feats[split]["lesion"]]
                for f in fams:
                    zs.append(z[(split, f)])
                    src = (va if split == "val" else te)
                    fm = src["dn"].metas if f in ("DN45", "RAND_NF") else src["lesion"].metas
                    metas += [dict(m, bbox_id=f"{f}:{m['bbox_id']}", finding_categories="") for m in fm]
                    raw_feats.append(feats[split][f])
                neg = torch.zeros(len(metas), dtype=torch.bool); neg[len((va if split == "val" else te)["lesion"].metas):] = True
                return torch.cat(zs), metas, torch.cat(raw_feats), neg

            for (cname, gtype), gate in list(gates.items()) + [(("none", "none"), None)]:
                # validation: clean and DN45 stress for lambda selection
                vq = z[("val", "lesion")]
                vg, vm, vf, vneg = gallery("val", ["DN45"])
                vprior_all = F.logsigmoid(gate(vf)) if gate is not None else torch.zeros(len(vm))
                nvl = len(va["lesion"].metas)
                base_clean = None
                cands = []
                for lam in (LAMS if gate is not None else (0.0,)):
                    rc = evaluate_sim(vq @ vg[:nvl].T + lam * vprior_all[:nvl][None, :], va["lesion"].metas)
                    rs = evaluate_sim(vq @ vg.T + lam * vprior_all[None, :], va["lesion"].metas, vm, gallery_negative_mask=vneg)
                    sc = 0.5 * rc.metrics["map_at_10"] + 0.5 * rc.metrics["macro_map_at_10"]
                    ss = 0.5 * rs.metrics["map_at_10"] + 0.5 * rs.metrics["macro_map_at_10"]
                    if base_clean is None:
                        base_clean = sc
                    cands.append((lam, sc, ss))
                ok = [c for c in cands if c[1] >= base_clean - 0.01]
                lam_c = max(ok, key=lambda c: c[2])[0]
                lam_u = max(cands, key=lambda c: c[2])[0]
                for lam_tag, lam in (("constrained", lam_c), ("unconstrained", lam_u)):
                    tq = z[("test", "lesion")]
                    rc = evaluate_sim(tq @ tq.T + lam * (F.logsigmoid(gate(feats["test"]["lesion"])) if gate is not None else torch.zeros(nl))[None, :], te["lesion"].metas)
                    row = {"seed": seed, "head_seed": hs, "kind": "retrieval", "config": cname, "gate": gtype, "lambda_rule": lam_tag, "lambda": lam,
                           "clean_map": rc.metrics["map_at_10"], "clean_macro": rc.metrics["macro_map_at_10"]}
                    for famset in (["DN45"], ["RAND_LES"], ["RAND_NF"], ["DN45", "RAND_NF", "RAND_LES"]):
                        tg, tm, tf, tneg = gallery("test", famset)
                        prior = F.logsigmoid(gate(tf)) if gate is not None else torch.zeros(len(tm))
                        r = evaluate_sim(tq @ tg.T + lam * prior[None, :], te["lesion"].metas, tm, gallery_negative_mask=tneg)
                        tag = "MIXED" if len(famset) > 1 else famset[0]
                        row[f"{tag}_map"] = r.metrics["map_at_10"]; row[f"{tag}_macro"] = r.metrics["macro_map_at_10"]
                        row[f"{tag}_negfrac5"] = r.metrics["neg_frac_at_5"]
                    rows.append(row)
                if hs == args.head_seeds[0] and gate is not None:
                    tg, tm, tf, tneg = gallery("test", ["DN45"])
                    prior = F.logsigmoid(gate(tf))
                    for lam in LAMS:
                        rc = evaluate_sim(z[("test", "lesion")] @ tg[:nl].T + lam * prior[:nl][None, :], te["lesion"].metas)
                        rs = evaluate_sim(z[("test", "lesion")] @ tg.T + lam * prior[None, :], te["lesion"].metas, tm, gallery_negative_mask=tneg)
                        sweep.append({"seed": seed, "config": cname, "gate": gtype, "lambda": lam, "clean_map": rc.metrics["map_at_10"],
                                      "stress_map": rs.metrics["map_at_10"], "negfrac5": rs.metrics["neg_frac_at_5"]})
            print(f"seed={seed} hs={hs} retrieval done", flush=True)
    write_rows(args.out / "results.csv", rows)
    write_rows(args.out / "pareto_sweep.csv", sweep)
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["kind"], r["config"], r["gate"], r.get("family", ""), r.get("lambda_rule", ""))
        for k, v in r.items():
            if isinstance(v, float) and k not in ("seed", "head_seed"):
                agg[key][k].append(v)
    table = [{"kind": k[0], "config": k[1], "gate": k[2], "family": k[3], "lambda_rule": k[4],
              **{m: f"{np.mean(v):.4f} +/- {np.std(v, ddof=1) if len(v) > 1 else 0:.4f}" for m, v in d.items()}} for k, d in agg.items()]
    write_rows(args.out / "summary.csv", table)
    write_json(args.out / "config.json", {k: str(v) for k, v in vars(args).items()})


if __name__ == "__main__":
    main()
