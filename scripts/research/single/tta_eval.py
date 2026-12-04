"""Flip test-time augmentation for single-model runs (no training).

Every crop (query and gallery) is embedded as itself and mirrored: z = l2(z(x) + z(flip x)), s = (s(x) + s(flip x)) / 2.
Reports J and MAD@5 at w = 1 and w = .5 with and without TTA (seed means) and paired bootstraps, on val, test and CMMD.

  python tta_eval.py S3-STEER
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent))
from embed_run import load_net  # noqa: E402
from ftlib import OUT_ROOT, Data, embed, retrieval_metrics, steer_sim  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
from task3 import paired_j  # noqa: E402


def main() -> None:
    dev = torch.device("cuda")
    data = Data(dev)
    for tag in sys.argv[1:]:
        acc: dict[str, list] = {}
        per: dict[str, list] = {}
        for d in sorted(p for p in (OUT_ROOT / tag).glob("seed*") if (p / "eval.pt").exists()):
            net, a = load_net(tag, int(d.name[4:]), dev)
            rho = float(net.rho()) if net.axis is not None else 1.0
            for sp in ("val", "test", "cmmd"):
                u8 = data.eval_u8[sp]
                e0 = embed(net, u8, dev)
                e1 = embed(net, np.ascontiguousarray(u8[:, :, ::-1]), dev)
                variants = {"plain": e0, "tta": {"z": F.normalize(e0["z"] + e1["z"], dim=-1), **({"s": (e0["s"] + e1["s"]) / 2} if "s" in e0 else {})}}
                for name, e in variants.items():
                    for w in ((1.0, 0.5) if "s" in e else (1.0,)):
                        sim = None if w == 1.0 else steer_sim(e["z"], e["s"].float(), w, rho)
                        s, pq = retrieval_metrics(e["z"], data.metas[sp], sim=sim)
                        acc.setdefault(f"{sp} w{w} {name}", []).append((s["J"], s["birads_mad5"]))
                        per.setdefault(f"{sp} w{w} {name}", []).append(pq["ap_at_10"])
            del net
            torch.cuda.empty_cache()
        print(f"\n== {tag} (seed mean): J / MAD5  plain -> flip-TTA")
        for key in sorted({k.rsplit(" ", 1)[0] for k in acc}):
            p0, p1 = np.mean(acc[f"{key} plain"], 0), np.mean(acc[f"{key} tta"], 0)
            sp = key.split()[0]
            d = paired_j(np.nanmean(np.stack(per[f"{key} plain"]), 0), np.nanmean(np.stack(per[f"{key} tta"]), 0), data.metas[sp])
            print(f"  {key:12s} {p0[0]:.4f}/{p0[1]:.3f} -> {p1[0]:.4f}/{p1[1]:.3f}   dJ {d['dJ']:+.4f} p={d['dJ_p']:.4f}")


if __name__ == "__main__":
    main()
