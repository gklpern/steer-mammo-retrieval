"""Box robustness of single-model runs (EXP44 protocol), VinDr test.

Queries: the test lesions with perturbed boxes (build_perturbed_cache.py: exp1.25, exp1.5, shift = +15% of the box
side); gallery: the same lesions with their original boxes (embeddings from eval.pt). A query's own lesion, patient,
study and image are excluded. For models with a suspicion readout the w = .5 point is reported as well. Region (S4)
models get region nodes rebuilt from the perturbed box (region_nodes_perturbed.py); for the node-shuffle control the
test permutation of training/evaluation is applied to the perturbed nodes as well.

  python box_robustness.py S0-FT-B S3-STEER S3-AXIS S1-EMD-1 S2-SUPCON S4L-NODES
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from embed_run import load_net  # noqa: E402
from ftlib import OUT_ROOT, Data, Encoder, RetrievalNet, embed, retrieval_metrics  # noqa: E402
from losses import birads_expectation  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
from build_perturbed_cache import OUT as PERT, PERTS  # noqa: E402
from rcache import CACHE  # noqa: E402
from task3 import Task3  # noqa: E402


def readout(e: dict[str, torch.Tensor], a: dict, rho_model: float | None) -> tuple[torch.Tensor | None, float]:
    if "s" in e:
        return e["s"].float(), rho_model
    if "birads" in e:
        return birads_expectation(e["birads"], a["birads_loss"]), 1.0
    return None, 1.0


def load_region_net(tag: str, seed: int, dev: torch.device) -> tuple[RetrievalNet, dict]:
    d = OUT_ROOT / tag / f"seed{seed}"
    a = json.loads((d / "metrics.json").read_text(encoding="utf-8"))["args"]
    net = RetrievalNet(Encoder(a["enc"], a["rank"], a["alpha"], a["lora_drop"]), axis=a["axis"], region=True,
                       node_drop=a.get("node_drop", 0.2)).to(dev)
    net.load_state_dict(torch.load(d / "trainable_best.pt", weights_only=False), strict=False)
    return net.eval(), a


def main() -> None:
    dev = torch.device("cuda")
    metas = Task3().metas["test"]
    arrs = {p: np.load(PERT / f"{p}_tight_224.npy") for p in PERTS}
    data, pert_nodes = None, None
    for tag in sys.argv[1:]:
        res: dict[tuple[str, float], list[tuple[float, float]]] = {}
        for d in sorted(p for p in (OUT_ROOT / tag).glob("seed*") if (p / "eval.pt").exists()):
            seed = int(d.name[4:])
            a = json.loads((d / "metrics.json").read_text(encoding="utf-8"))["args"]
            qnodes = {}
            if a.get("region"):
                if data is None:
                    data = Data(dev)
                    pert_nodes = torch.load(CACHE / "ft" / "nodes_dinov2_b_perturbed.pt", weights_only=False)
                net, a = load_region_net(tag, seed, dev)
                data.load_nodes(dev, shuffle_seed=seed + 7 if a.get("node_shuffle") else None)
                perm = data.node_perm.get("test")
                for p in PERTS:
                    qnodes[p] = {k: (v[perm] if perm is not None else v) for k, v in pert_nodes[p].items()}
            else:
                net, a = load_net(tag, seed, dev)
            g = torch.load(d / "eval.pt", weights_only=False)["test"]["emb"]
            rho = float(net.rho()) if net.axis is not None else None
            gs, grho = readout(g, a, rho)
            ws = (1.0, 0.5) if gs is not None else (1.0,)
            for cond in ["orig"] + list(PERTS):
                q = g if cond == "orig" else embed(net, arrs[cond], dev, nodes=qnodes.get(cond))
                qs, _ = readout(q, a, rho)
                for w in ws:
                    if gs is None:
                        sim = q["z"] @ g["z"].T
                    else:
                        sim = w * (q["z"] @ g["z"].T) + (1 - w) * torch.exp(-(qs[:, None] - gs[None, :]) ** 2 / (2 * grho ** 2))
                    s, _ = retrieval_metrics(g["z"], metas, sim=sim)
                    res.setdefault((cond, w), []).append((s["J"], s["birads_mad5"]))
            del net
            torch.cuda.empty_cache()
        if not res:
            continue
        print(f"\n== {tag} (seed mean, n={len(res[('orig', 1.0)])}): J / MAD5, and the J drop against orig", flush=True)
        for w in sorted({w for _, w in res}, reverse=True):
            base = np.mean(res[("orig", w)], 0)
            cells = [f"orig {base[0]:.4f}/{base[1]:.3f}"]
            for cond in PERTS:
                m = np.mean(res[(cond, w)], 0)
                cells.append(f"{cond} {m[0]:.4f}/{m[1]:.3f} ({m[0] - base[0]:+.4f})")
            print(f"  w={w:.1f}  " + "  ".join(cells), flush=True)


if __name__ == "__main__":
    main()
