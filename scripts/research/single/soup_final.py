"""Final one-model system from the uniform model soup: soup + flip TTA + steer-alphaQE, against the committee.

Builds the uniform-merge soup (soup_eval.make_soup) of the given ingredients, embeds val/test/CMMD plainly and with
flip TTA, applies steerable alpha-QE with (n, alpha) chosen on VinDr val per w (rerank_steer.GRID, objective J + NDCG_w)
and compares against the W3-C+aQE committee (exp42b per-query AP) and against plain S3-STEER (seed-mean per-query AP).
Saves per-query arrays to results/research_2026_09/single/S7-SOUP-I42/soup_final_perquery.pt.

  python soup_final.py [--out TAG] S3-STEER/seed42 S7-SOUP-I42/seed123 S7-SOUP-I42/seed2026 S7-SOUP-I42/seed7 S7-SOUP-I42/seed99
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent))
from ftlib import OUT_ROOT, Data, birads_value, embed, retrieval_metrics, steer_sim  # noqa: E402
from losses import relevance_parts  # noqa: E402
from rerank_steer import GRID, expand, ndcg  # noqa: E402
from soup_eval import build, make_soup  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
from featlib import eligibility, label_matrix  # noqa: E402
from task3 import L3, OUT_ROOT as T3, paired_j  # noqa: E402

SPLITS = ("val", "test", "cmmd")
WS = (1.0, 0.5)


def main() -> None:
    dev = torch.device("cuda")
    args = sys.argv[1:]
    out_tag = "S7-SOUP-I42"
    if args and args[0] == "--out":
        out_tag, args = args[1], args[2:]
    ingredients = [OUT_ROOT / x for x in args]
    a0 = json.loads((ingredients[0] / "metrics.json").read_text(encoding="utf-8"))["args"]
    states = [torch.load(d / "trainable_best.pt", weights_only=False) for d in ingredients]
    data = Data(dev)
    net = make_soup(build(a0, dev), states, "merge")
    rho = float(net.rho())
    rel = {sp: relevance_parts(label_matrix(data.metas[sp], L3), torch.tensor([birads_value(m.get("birads")) for m in data.metas[sp]]), 1.0)
           for sp in SPLITS}
    elig = {sp: eligibility(data.metas[sp], data.metas[sp]) for sp in SPLITS}
    emb = {}
    for sp in SPLITS:
        e0 = embed(net, data.eval_u8[sp], dev)
        e1 = embed(net, np.ascontiguousarray(data.eval_u8[sp][:, :, ::-1]), dev)
        emb[sp] = {"plain": (e0["z"], e0["s"].float()),
                   "tta": (F.normalize(e0["z"] + e1["z"], dim=-1), ((e0["s"] + e1["s"]) / 2).float())}
        if sp == "cmmd":
            from ftlib import auc
            mal = np.array([m["pathology"] == "Malignant" for m in data.metas["cmmd"]])
            print(f"soup suspicion axis: CMMD malignancy AUC {auc(e0['s'].numpy(), mal):.3f}")
    per, rows = {}, {}
    for w in WS:
        for base in ("plain", "tta"):
            zv, sv = emb["val"][base]
            best = max(GRID, key=lambda p: (lambda sim: retrieval_metrics(zv, data.metas["val"], sim=sim)[0]["J"]
                                            + ndcg(sim, w * rel["val"][0] + (1 - w) * rel["val"][1], elig["val"]))(expand(zv, sv, w, rho, elig["val"], **p)))
            for sp in SPLITS:
                z, s = emb[sp][base]
                for name, sim in ((base, steer_sim(z, s, w, rho)), (f"{base}+aQE", expand(z, s, w, rho, elig[sp], **best))):
                    m, pq = retrieval_metrics(z, data.metas[sp], sim=sim)
                    rows[(sp, w, name)] = (m["J"], m["birads_mad5"], ndcg(sim, w * rel[sp][0] + (1 - w) * rel[sp][1], elig[sp]))
                    per[f"{sp}|{w}|{name}"] = pq["ap_at_10"]
    (OUT_ROOT / out_tag).mkdir(parents=True, exist_ok=True)
    torch.save(per, OUT_ROOT / out_tag / "soup_final_perquery.pt")
    print("soup (one model): J / MAD5 / NDCG_w")
    for sp in SPLITS:
        for w in WS:
            print(f"  {sp:5s} w={w:.1f}  " + "  ".join(f"{n} {rows[(sp, w, n)][0]:.4f}/{rows[(sp, w, n)][1]:.3f}/{rows[(sp, w, n)][2]:.4f}"
                                                      for n in ("plain", "tta", "plain+aQE", "tta+aQE")))
    fin = {}
    for fn in ("per_query_a.pt", "per_query_b.pt"):  # W3-C+AQE is in _a; _b (SAP2 systems) is optional
        if fn == "per_query_a.pt" or (T3 / "exp42b_final_ccp" / fn).exists():
            fin.update(torch.load(T3 / "exp42b_final_ccp" / fn, weights_only=False))
    steer = torch.load(OUT_ROOT / "S3-STEER" / "final_system_perquery.pt", weights_only=False)
    for sp in ("test", "cmmd"):
        for name in ("plain", "tta+aQE"):
            ours = per[f"{sp}|1.0|{name}"]
            d1 = paired_j(fin["W3-C+AQE"][sp]["ap_at_10"], ours, data.metas[sp])
            d2 = paired_j(steer[f"{sp}|1.0|{name}"], ours, data.metas[sp])
            print(f"  soup {name} w=1, {sp}: vs committee W3-C+AQE dJ {d1['dJ']:+.4f} p={d1['dJ_p']:.4f} | "
                  f"vs S3-STEER seed-mean ({name}) dJ {d2['dJ']:+.4f} p={d2['dJ_p']:.4f}")


if __name__ == "__main__":
    main()
