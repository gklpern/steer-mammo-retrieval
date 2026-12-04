"""The committee reference (W3-C+AQE of task3/exp42b_final_ccp) re-run to get the metrics it never stored.

exp42b saved only per-query ranking metrics (AP@10, R@k, P@k, BI-RADS top-1/P@5), so the paper's tables had no
BI-RADS MAD@5, pathology agreement (Path@5) or kNN malignancy AUC for the committee. This script repeats W3-C+AQE
exactly (same inputs, the 27 heads with the same seeds, the alpha-QE choice on VinDr val, three replicates) and stores
per-run per-query arrays:

  results/research_2026_09/task3/exp42b_final_ccp/extra_W3-C+AQE.pt
     {"test": {"ap", "mad5"}, "cmmd": {"ap", "mad5", "path5", "knn"}: arrays [3 runs, n]; "aqe": choices;
      "repro": |J difference| to the stored per_query_a.pt}

  python committee_extra.py        # GPU, about 10 min
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent))
from ftlib import retrieval_metrics  # noqa: E402
from paper_v4_export import knn_score, load_metas  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
from build_window_cache import OUT as WIN  # noqa: E402
from exp10_final_system import FROZEN  # noqa: E402
from exp21_task3_baselines import Features  # noqa: E402
from exp32_rerank import GRIDS, concat, patients, rerank  # noqa: E402
from featlib import eligibility, evaluate_sim  # noqa: E402
from heads_task3 import embedx, fit_headx  # noqa: E402
from task3 import OUT_ROOT, Task3, summarize, targets  # noqa: E402

OUT = OUT_ROOT / "exp42b_final_ccp"
N = F.normalize


def center(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return N(x - ref.mean(0, keepdim=True), dim=-1)


def main() -> None:
    dev = torch.device("cuda")
    task = Task3()
    fe = Features(task)
    ntr, nva = len(task.idx["train"]), len(task.idx["val"])
    keys = [task.records[i]["key"] for i in task.idx["train"] + task.idx["val"] + task.idx["test"]]
    y = targets(task.metas["train"])
    sl = {"tr": slice(0, ntr), "va": slice(ntr, ntr + nva), "te": slice(ntr + nva, len(keys))}
    metas = {"va": task.metas["val"], "te": task.metas["test"], "cm": fe.cmmd_metas}
    ref = load_metas()
    assert [m["bbox_id"] for m in metas["cm"]] == [m["bbox_id"] for m in ref["cmmd"]], "CMMD order differs from the export"
    pats = {k: patients(m) for k, m in metas.items()}
    mal = np.array([m["pathology"] == "Malignant" for m in metas["cm"]])
    inputs = {}
    for b in FROZEN:  # the W3-C representation of exp42b (block-wise dataset centring)
        w = torch.load(WIN / f"feat_{b}.pt", weights_only=False)
        assert w["vindr_keys"] == keys
        t, v = fe.vindr(b, task.idx["train"] + task.idx["val"] + task.idx["test"])
        ct, cv = fe.cmmd[b]["tight_224"], fe.cmmd[b]["global_224"]
        blocks = {"t": (t, ct), "zin": (N(w["vindr"]["zin"], dim=-1), N(w["cmmd"]["zin"], dim=-1)),
                  "con": (N(w["vindr"]["zin"] - w["vindr"]["zring"], dim=-1), N(w["cmmd"]["zin"] - w["cmmd"]["zring"], dim=-1)),
                  "v": (v, cv)}
        (tv, tc), (zv, zc), (kv, kc), (gv, gc) = [(center(xv, xv[:ntr]), center(xc, xc)) for xv, xc in
                                                  (blocks["t"], blocks["zin"], blocks["con"], blocks["v"])]
        inputs[b] = ((N(torch.cat([tv, zv, kv], 1), dim=-1), gv), (N(torch.cat([tc, zc, kc], 1), dim=-1), gc))
    out = {"test": {"ap": [], "mad5": []}, "cmmd": {"ap": [], "mad5": [], "path5": [], "knn": []}, "aqe": []}
    elig_cm = eligibility(metas["cm"], metas["cm"])
    for r in range(3):
        Z = {"va": [], "te": [], "cm": []}
        for b in FROZEN:
            (xv, gv), (xc, gc) = inputs[b]
            for hs in range(3):
                seed = 5000 + 10 * hs + FROZEN.index(b) + 100 * r
                h = fit_headx("orthogonal", (xv[sl["tr"]], gv[sl["tr"]], None, y), (xv[sl["va"]], gv[sl["va"]], None, metas["va"]),
                              seed=seed, data_seed=42 + seed % 97).head.to(dev)
                Z["va"].append(embedx(h, xv[sl["va"]], gv[sl["va"]], None, dev))
                Z["te"].append(embedx(h, xv[sl["te"]], gv[sl["te"]], None, dev))
                Z["cm"].append(embedx(h, xc, gc, None, dev))
        Zc = {k: concat(torch.stack(v)) for k, v in Z.items()}
        best = max(GRIDS["AQE"], key=lambda p: summarize(evaluate_sim(rerank(Zc["va"], pats["va"], "AQE", p), metas["va"]).per_query, metas["va"])["J"])
        out["aqe"].append(best)
        for sp, k in (("test", "te"), ("cmmd", "cm")):
            sim = rerank(Zc[k], pats[k], "AQE", best)
            _, per = retrieval_metrics(None, metas[k], sim=sim)
            out[sp]["ap"].append(per["ap_at_10"])
            out[sp]["mad5"].append(per["birads_mad5"])
            if sp == "cmmd":
                out[sp]["path5"].append(per["path_agree5"])
                out[sp]["knn"].append(knn_score(sim, elig_cm, mal))
        print(f"replicate {r}: aQE {best}", flush=True)
    for sp in ("test", "cmmd"):
        for k in list(out[sp]):
            out[sp][k] = np.stack(out[sp][k])
    stored = torch.load(OUT / "per_query_a.pt", weights_only=False)["W3-C+AQE"]
    out["repro"] = {}
    for sp, k in (("test", "te"), ("cmmd", "cm")):
        a_new, a_old = np.nanmean(out[sp]["ap"], 0), stored[sp]["ap_at_10"]
        y_ = np.array([[c in str(m["finding_categories"]).split("|") for c in ("Mass", "Suspicious Calcification", "Architectural Distortion")]
                       for m in metas[k]])
        j = lambda ap: 0.5 * (np.nanmean(ap) + np.mean([np.nanmean(ap[y_[:, c]]) for c in range(3)]))  # noqa: E731
        out["repro"][sp] = {"J_new": float(j(a_new)), "J_stored": float(j(a_old)), "max_abs_ap_diff": float(np.nanmax(np.abs(a_new - a_old)))}
        print(sp, out["repro"][sp], flush=True)
    torch.save(out, OUT / "extra_W3-C+AQE.pt")
    print("saved", OUT / "extra_W3-C+AQE.pt")


if __name__ == "__main__":
    main()
