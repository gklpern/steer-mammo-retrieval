"""Label-free re-ranking in the steerable space: alpha-query expansion with neighbours chosen by sim_w.

For query q and trade-off w, take the top-n eligible neighbours under sim_w, weight them by max(sim_w, 0)^alpha and
expand both factors: z_q' = l2(z_q + sum_i a_i z_i), s_q' = (s_q + sum_i a_i s_i) / (1 + sum_i a_i). The expanded query
is scored against the (unexpanded) gallery with sim_w. (n, alpha) are chosen on VinDr val per w (J + NDCG_w).

  python rerank_steer.py S3-STEER S1-EMD-1
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from ftlib import OUT_ROOT, birads_value, retrieval_metrics, steer_sim  # noqa: E402
from losses import birads_expectation, relevance_parts  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
from external_cmmd import CMMD  # noqa: E402
from featlib import eligibility, label_matrix  # noqa: E402
from task3 import L3, Task3, paired_j  # noqa: E402

GRID = [{"n": n, "a": a} for n, a in itertools.product((1, 2, 3, 5, 10), (1.0, 3.0))]
WS = (1.0, 0.8, 0.6, 0.5, 0.4, 0.2)


def ndcg(sim: torch.Tensor, r: torch.Tensor, elig: torch.Tensor, k: int = 10) -> float:
    disc = 1.0 / torch.log2(torch.arange(2, k + 2).float())
    order = sim.masked_fill(~elig, float("-inf")).argsort(1, descending=True)[:, :k]
    dcg = (torch.gather(r, 1, order) * disc).sum(1)
    ideal = (r.masked_fill(~elig, -1.0).sort(1, descending=True).values[:, :k].clamp_min(0) * disc).sum(1)
    ok = ideal > 0
    return float((dcg[ok] / ideal[ok]).mean())


def expand(z: torch.Tensor, s: torch.Tensor, w: float, rho: float, elig: torch.Tensor, n: int, a: float) -> torch.Tensor:
    sim = steer_sim(z, s, w, rho).masked_fill(~elig, float("-inf"))
    val, idx = sim.topk(n, dim=1)
    wt = val.clamp_min(0) ** a
    zq = torch.nn.functional.normalize(z + (wt[..., None] * z[idx]).sum(1), dim=-1)
    sq = (s + (wt * s[idx]).sum(1)) / (1 + wt.sum(1))
    return w * (zq @ z.T) + (1 - w) * torch.exp(-(sq[:, None] - s[None, :]) ** 2 / (2 * rho ** 2))


def main() -> None:
    t = Task3()
    cm = [m for m in CMMD().metas if m["finding_categories"] in L3]
    metas = {"val": t.metas["val"], "test": t.metas["test"], "cmmd": cm}
    rel, elig = {}, {}
    for sp, m in metas.items():
        y = label_matrix(m, L3)
        b = torch.tensor([birads_value(x.get("birads")) for x in m])
        rel[sp] = relevance_parts(y, b, 1.0)
        elig[sp] = eligibility(m, m)
    for tag in sys.argv[1:]:
        rows, perq = {}, {}
        for d in sorted(p for p in (OUT_ROOT / tag).glob("seed*") if (p / "metrics.json").exists() and (p / "eval.pt").exists()):
            mj = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            st = torch.load(d / "eval.pt", weights_only=False)
            for w in WS:
                def score(sp: str, sim: torch.Tensor) -> tuple[float, float, float]:
                    s_, _ = retrieval_metrics(st[sp]["emb"]["z"], metas[sp], sim=sim)
                    jac, kb = rel[sp]
                    return s_["J"], s_["birads_mad5"], ndcg(sim, w * jac + (1 - w) * kb, elig[sp])

                def readout(sp: str) -> tuple[torch.Tensor, torch.Tensor, float]:
                    e = st[sp]["emb"]
                    if "s" in e:
                        return e["z"], e["s"].float(), mj["rho"]
                    return e["z"], birads_expectation(e["birads"], mj["args"]["birads_loss"]), 1.0

                zv, sv, rho = readout("val")
                best = max(GRID, key=lambda p: sum(score("val", expand(zv, sv, w, rho, elig["val"], **p))[::2]))
                for sp in metas:
                    z, s, rho = readout(sp)
                    sb, sn = steer_sim(z, s, w, rho), expand(z, s, w, rho, elig[sp], **best)
                    base = score(sp, sb)
                    new = score(sp, sn)
                    rows.setdefault((sp, w), []).append(base + new)
                    for name, sim in (("base", sb), ("aqe", sn)):
                        per = retrieval_metrics(z, metas[sp], sim=sim)[1]["ap_at_10"]
                        perq.setdefault((sp, w, name), []).append(per)
        print(f"\n== {tag}: seed mean  [base J / MAD5 / NDCG_w]  ->  [steer-aQE J / MAD5 / NDCG_w]")
        for (sp, w), v in sorted(rows.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
            m = np.mean(v, 0)
            print(f"{sp:5s} w={w:.1f}  {m[0]:.4f} / {m[1]:.3f} / {m[2]:.4f}  ->  {m[3]:.4f} / {m[4]:.3f} / {m[5]:.4f}")
        for sp in ("test", "cmmd"):
            for w in (1.0, 0.5):
                a = np.nanmean(np.stack(perq[(sp, w, "base")]), 0)
                b = np.nanmean(np.stack(perq[(sp, w, "aqe")]), 0)
                d = paired_j(a, b, metas[sp])
                print(f"   paired steer-aQE vs base, {sp} w={w:.1f}: dJ {d['dJ']:+.4f} [{d['dJ_ci'][0]:+.4f}, {d['dJ_ci'][1]:+.4f}] p={d['dJ_p']:.4f}")


if __name__ == "__main__":
    main()
