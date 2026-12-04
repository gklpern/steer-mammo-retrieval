"""Final single-model system: STEER + flip TTA + steer-alphaQE (test-time only; one trained model).

For every seed of a tag: embeddings with flip TTA, then steerable alpha-query expansion with (n, alpha) chosen on VinDr
val per w (rerank_steer.GRID). Reports val / test / CMMD J, MAD@5, NDCG_w at w = 1 and w = .5 for: plain, TTA,
aQE, TTA+aQE (seed means), and paired bootstraps of TTA+aQE against plain.

  python final_system.py S3-STEER
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent))
from embed_run import load_net  # noqa: E402
from ftlib import OUT_ROOT, Data, birads_value, embed, retrieval_metrics, steer_sim  # noqa: E402
from losses import relevance_parts  # noqa: E402
from rerank_steer import GRID, expand, ndcg  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
from featlib import eligibility, label_matrix  # noqa: E402
from task3 import L3, paired_j  # noqa: E402

SPLITS = ("val", "test", "cmmd")
WS = (1.0, 0.5)


def main() -> None:
    dev = torch.device("cuda")
    data = Data(dev)
    rel = {sp: relevance_parts(label_matrix(data.metas[sp], L3), torch.tensor([birads_value(m.get("birads")) for m in data.metas[sp]]), 1.0)
           for sp in SPLITS}
    elig = {sp: eligibility(data.metas[sp], data.metas[sp]) for sp in SPLITS}
    for tag in sys.argv[1:]:
        acc: dict[str, list] = {}
        per: dict[str, list] = {}
        for d in sorted(p for p in (OUT_ROOT / tag).glob("seed*") if (p / "eval.pt").exists()):
            net, a = load_net(tag, int(d.name[4:]), dev)
            rho = float(net.rho())
            emb = {}
            for sp in SPLITS:
                e0 = embed(net, data.eval_u8[sp], dev)
                e1 = embed(net, np.ascontiguousarray(data.eval_u8[sp][:, :, ::-1]), dev)
                emb[sp] = {"plain": (e0["z"], e0["s"].float()),
                           "tta": (F.normalize(e0["z"] + e1["z"], dim=-1), ((e0["s"] + e1["s"]) / 2).float())}
            del net
            torch.cuda.empty_cache()
            for w in WS:
                for base in ("plain", "tta"):
                    zv, sv = emb["val"][base]
                    best = max(GRID, key=lambda p: (lambda sim: retrieval_metrics(zv, data.metas["val"], sim=sim)[0]["J"]
                                                    + ndcg(sim, w * rel["val"][0] + (1 - w) * rel["val"][1], elig["val"]))(
                        expand(zv, sv, w, rho, elig["val"], **p)))
                    for sp in SPLITS:
                        z, s = emb[sp][base]
                        for name, sim in ((base, steer_sim(z, s, w, rho)), (f"{base}+aQE", expand(z, s, w, rho, elig[sp], **best))):
                            m, pq = retrieval_metrics(z, data.metas[sp], sim=sim)
                            nd = ndcg(sim, w * rel[sp][0] + (1 - w) * rel[sp][1], elig[sp])
                            acc.setdefault((sp, w, name), []).append((m["J"], m["birads_mad5"], nd))
                            per.setdefault((sp, w, name), []).append(pq["ap_at_10"])
        torch.save({f"{sp}|{w}|{name}": np.nanmean(np.stack(v), 0) for (sp, w, name), v in per.items()},
                   OUT_ROOT / tag / "final_system_perquery.pt")
        print(f"\n== {tag} (seed mean): J / MAD5 / NDCG_w")
        for sp in SPLITS:
            for w in WS:
                cells = []
                for name in ("plain", "tta", "plain+aQE", "tta+aQE"):
                    m = np.mean(acc[(sp, w, name)], 0)
                    cells.append(f"{name} {m[0]:.4f}/{m[1]:.3f}/{m[2]:.4f}")
                d = paired_j(np.nanmean(np.stack(per[(sp, w, "plain")]), 0), np.nanmean(np.stack(per[(sp, w, "tta+aQE")]), 0), data.metas[sp])
                print(f"  {sp:5s} w={w:.1f}  " + "  ".join(cells) + f"   | tta+aQE vs plain dJ {d['dJ']:+.4f} [{d['dJ_ci'][0]:+.4f}, {d['dJ_ci'][1]:+.4f}] p={d['dJ_p']:.4f}")


if __name__ == "__main__":
    main()
