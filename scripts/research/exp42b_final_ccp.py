"""EXP42b: final hold-out table (pre-registered 2026-09-29 after the zero-sum-family screening).

Screening outcome: no learned zero-sum variant beat the fixed CCP on CMMD-dev; CCP + dataset centering (EXP38) and
alpha-QE (EXP32/33) are the components that passed. This run gives the complete hold-out table, 3 replicates,
EXP21 seeds, ROI+global orthogonal head:
  T0, T0-C, W3, W3-C   exactly the representations of EXP38 (block-wise dataset centering), each without and with aQE
  SAP2, SAP2-C         signed attention pooling (best in-domain method in CV) for the in-domain comparison
Splits: VinDr test, CMMD (all), CMMD-dev, CMMD-conf (each half is its own gallery, also for aQE).
Note (protocol): CMMD-conf was already seen for T0/T0-C/W3/W3-C without aQE in EXP38, so W3-C(+aQE) on CMMD-conf is
exploratory; SAP2 has not been evaluated on any hold-out split before (pre-registered: SAP2 > W3 on VinDr test).
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent))
from build_window_cache import OUT as WIN  # noqa: E402
from cmmd_split import cmmd_halves  # noqa: E402
from exp10_final_system import FROZEN  # noqa: E402
from exp21_task3_baselines import Features  # noqa: E402
from exp32_rerank import GRIDS, concat, patients, rerank  # noqa: E402
from featlib import evaluate_sim, write_rows  # noqa: E402
from heads_task3 import embedx, fit_headx  # noqa: E402
from heads_zs import embed_zs, fit_zs  # noqa: E402
from task3 import OUT_ROOT, Task3, paired_j, summarize, targets  # noqa: E402

OUT = OUT_ROOT / "exp42b_final_ccp"
N = F.normalize


def center(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return N(x - ref.mean(0, keepdim=True), dim=-1)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=["T0", "T0-C", "W3", "W3-C", "SAP2", "SAP2-C"])
    ap.add_argument("--tag", default="", help="output suffix, so that two processes can run in parallel")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    task = Task3()
    fe = Features(task)
    ntr, nva = len(task.idx["train"]), len(task.idx["val"])
    keys = [task.records[i]["key"] for i in task.idx["train"] + task.idx["val"] + task.idx["test"]]
    y = targets(task.metas["train"])
    halves = cmmd_halves()
    sl = {"tr": slice(0, ntr), "va": slice(ntr, ntr + nva), "te": slice(ntr + nva, len(keys))}
    metas = {"va": task.metas["val"], "te": task.metas["test"], "cm": fe.cmmd_metas}
    pats = {k: patients(m) for k, m in metas.items()}
    inputs = {}
    for b in FROZEN:
        w = torch.load(WIN / f"feat_{b}.pt", weights_only=False)
        z = torch.load(WIN / f"bins_{b}.pt", weights_only=False)
        assert w["vindr_keys"] == keys and z["vindr_keys"] == keys
        t, v = fe.vindr(b, task.idx["train"] + task.idx["val"] + task.idx["test"])
        ct, cv = fe.cmmd[b]["tight_224"], fe.cmmd[b]["global_224"]
        blocks = {"t": (t, ct), "zin": (N(w["vindr"]["zin"], dim=-1), N(w["cmmd"]["zin"], dim=-1)),
                  "con": (N(w["vindr"]["zin"] - w["vindr"]["zring"], dim=-1), N(w["cmmd"]["zin"] - w["cmmd"]["zring"], dim=-1)),
                  "v": (v, cv)}
        inputs[b] = {}
        for centred in (False, True):
            def blk(name):
                xv, xc = blocks[name]
                return (center(xv, xv[:ntr]), center(xc, xc)) if centred else (xv, xc)
            (tv, tc), (zv, zc), (kv, kc), (gv, gc) = blk("t"), blk("zin"), blk("con"), blk("v")
            inputs[b][("T0", centred)] = ((tv, gv), (tc, gc))
            inputs[b][("W3", centred)] = ((N(torch.cat([tv, zv, kv], 1), dim=-1), gv), (N(torch.cat([tc, zc, kc], 1), dim=-1), gc))
            # SAP2 inputs: tight + global (centred like above) and the band statistics (band means shifted by the dataset mean token)
            S_v, S_c = z["vindr"]["S"], z["cmmd"]["S"]
            if centred:
                S_v = S_v - z["vindr"]["n"].unsqueeze(-1) * z["vindr"]["mu"][:ntr].mean(0).view(1, 1, -1)
                S_c = S_c - z["cmmd"]["n"].unsqueeze(-1) * z["cmmd"]["mu"].mean(0).view(1, 1, -1)
            inputs[b][("SAP2", centred)] = ((tv, gv, S_v, z["vindr"]["n"], z["vindr"]["sd"]), (tc, gc, S_c, z["cmmd"]["n"], z["cmmd"]["sd"]))
    store, rows, chosen = {}, [], defaultdict(list)
    for name in args.systems:
        rep, centred = name.split("-")[0], name.endswith("-C")
        per = {f"{name}{s}": defaultdict(list) for s in ("", "+AQE")}
        for r in range(3):
            Z = {"va": [], "te": [], "cm": []}
            for b in FROZEN:
                V, C = inputs[b][(rep, centred)]
                for hs in range(3):
                    seed = 5000 + 10 * hs + FROZEN.index(b) + 100 * r
                    if rep == "SAP2":
                        part = lambda d, s: tuple(x[s] for x in d)  # noqa: E731
                        h = fit_zs("sap", 2, (*part(V, sl["tr"]), y), (*part(V, sl["va"]), metas["va"]), seed=seed, data_seed=42 + seed % 97).head.to(dev)
                        for k, (d, s) in (("va", (V, sl["va"])), ("te", (V, sl["te"])), ("cm", (C, slice(None)))):
                            tt, aa, SS, nn, sdd = part(d, s)
                            Z[k].append(embed_zs(h, tt, aa, SS, nn, dev, sd=sdd))
                    else:
                        (xv, gv), (xc, gc) = V, C
                        h = fit_headx("orthogonal", (xv[sl["tr"]], gv[sl["tr"]], None, y), (xv[sl["va"]], gv[sl["va"]], None, metas["va"]),
                                      seed=seed, data_seed=42 + seed % 97).head.to(dev)
                        Z["va"].append(embedx(h, xv[sl["va"]], gv[sl["va"]], None, dev))
                        Z["te"].append(embedx(h, xv[sl["te"]], gv[sl["te"]], None, dev))
                        Z["cm"].append(embedx(h, xc, gc, None, dev))
            Zc = {k: concat(torch.stack(v)) for k, v in Z.items()}
            best = max(GRIDS["AQE"], key=lambda p: summarize(evaluate_sim(rerank(Zc["va"], pats["va"], "AQE", p), metas["va"]).per_query, metas["va"])["J"])
            chosen[name].append(best)
            for sfx, method, p in (("", "BASE", {}), ("+AQE", "AQE", best)):
                res = {"test": evaluate_sim(rerank(Zc["te"], pats["te"], method, p), metas["te"]).per_query,
                       "cmmd": evaluate_sim(rerank(Zc["cm"], pats["cm"], method, p), metas["cm"]).per_query}
                for hn, mask in halves.items():
                    idx = np.where(mask)[0]
                    res[f"cmmd_{hn}"] = evaluate_sim(rerank(Zc["cm"][idx], pats["cm"][idx], method, p), [metas["cm"][i] for i in idx]).per_query
                row = {"system": f"{name}{sfx}", "run": r}
                for k, v in res.items():
                    per[f"{name}{sfx}"][k].append(v)
                    m = metas["te"] if k == "test" else (metas["cm"] if k == "cmmd" else [metas["cm"][i] for i in np.where(halves[k.split("_")[1]])[0]])
                    s = summarize(v, m)
                    row[f"{k}_J"], row[f"{k}_map"], row[f"{k}_macro"], row[f"{k}_AD"] = s["J"], s["map_at_10"], s["macro_map_at_10"], s["ap_Architectural Distortion"]
                rows.append(row)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k.endswith("_J") or k in ("system", "run")}, flush=True)
        avg = lambda lst: {k: np.nanmean(np.stack([q[k] for q in lst]), 0) for k in lst[0]}  # noqa: E731
        for sysname, d in per.items():
            store[sysname] = {k: avg(v) for k, v in d.items()}
        torch.save(store, OUT / f"per_query{args.tag}.pt")
    for other in OUT.glob("per_query*.pt"):  # systems finished by a parallel process (other --tag)
        for k, v in torch.load(other, weights_only=False).items():
            store.setdefault(k, v)
    splits = {"test": metas["te"], "cmmd": metas["cm"], **{f"cmmd_{h}": [metas["cm"][i] for i in np.where(m)[0]] for h, m in halves.items()}}
    comps = []
    for a, b in (("T0", "W3-C+AQE"), ("T0", "W3-C"), ("T0-C", "W3-C"), ("W3", "W3-C+AQE"), ("W3-C", "W3-C+AQE"),
                 ("W3", "SAP2"), ("T0", "SAP2"), ("W3-C", "SAP2-C"), ("W3-C+AQE", "SAP2-C+AQE"), ("T0", "SAP2-C+AQE")):
        if a not in store or b not in store:
            continue
        for split, m in splits.items():
            d = paired_j(store[a][split]["ap_at_10"], store[b][split]["ap_at_10"], m)
            comps.append({"system": b, "vs": a, "split": split, **{k: (f"[{x[0]:.4f}, {x[1]:.4f}]" if isinstance(x, tuple) else x) for k, x in d.items()}})
            print(b, "vs", a, split, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in d.items() if not k.endswith("_ci")}, flush=True)
    write_rows(OUT / f"runs{args.tag}.csv", rows)
    write_rows(OUT / f"paired{args.tag}.csv", comps)
    write_rows(OUT / f"aqe_choices{args.tag}.csv", [{"system": k, "choices": " | ".join(map(str, v))} for k, v in chosen.items()])


if __name__ == "__main__":
    main()
