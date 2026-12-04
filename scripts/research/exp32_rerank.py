"""EXP32 (method M9): gallery-manifold re-ranking of the committee, CV screening (CPU, training-free).

The committee similarity is the dot product of the concatenated member embeddings Z = [z_1 .. z_27] / sqrt(27).
  BASE   committee cosine
  AQE    alpha-query expansion (Radenovic et al. 2018): q' = norm(sum_{i in {q} + top-n} (q . g_i)^a g_i)
  DBA    database-side augmentation (the same expansion applied to every gallery item) + AQE
  DIFF   manifold ranking (Zhou et al. 2004; Iscen et al. 2017): mutual-kNN affinity A = s^gamma among gallery
         items, f = (I - alpha S)^-1 y_q, y_q = query similarities to its k nearest gallery items
Leakage rule: for every query, all items of its own patient are removed from the gallery BEFORE expansion or
diffusion (they would not exist at deployment and would otherwise act as bridges). Hyperparameters are chosen on
the validation split (own gallery, same rule) per fold. Embeddings: EXP24 fold embeddings (= EXP22 V0).
Gate: dJ >= +0.01 (p < .05) vs BASE, no finding's AP below its MDE.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent))
from featlib import evaluate_sim, write_rows  # noqa: E402
from task3 import OUT_ROOT, Task3, cv_evaluate, paired_j, summarize  # noqa: E402

OUT = OUT_ROOT / "exp32_rerank"
EMB = OUT_ROOT / "exp24_ccmlo_oracle" / "fold_embeddings.pt"
GRIDS = {
    "AQE": [{"n": n, "a": a} for n, a in itertools.product((1, 2, 3, 5, 10), (1.0, 3.0))],
    "DBA": [{"n": n, "a": a} for n, a in itertools.product((1, 2, 3, 5), (1.0, 3.0))],
    "DIFF": [{"k": k, "alpha": al, "gamma": g} for k, al, g in itertools.product((5, 10, 20), (0.5, 0.8, 0.95), (1.0, 3.0))],
}


def concat(z: torch.Tensor) -> torch.Tensor:
    """[members, n, d] -> [n, members*d] with unit norm (dot product = mean member cosine)."""
    return (z.permute(1, 0, 2).reshape(z.shape[1], -1) / np.sqrt(z.shape[0])).double()


def patients(metas) -> np.ndarray:
    return np.array([str(m["patient_id"]) for m in metas])


def expand(Z: torch.Tensor, S: torch.Tensor, elig: torch.Tensor, n: int, a: float) -> torch.Tensor:
    """alpha-QE of every row of Z using its top-n eligible neighbours (rows = items, S = Z Z^T)."""
    s = S.masked_fill(~elig, float("-inf"))
    val, idx = s.topk(n, dim=1)
    w = val.clamp_min(0) ** a
    out = Z + (w[..., None] * Z[idx]).sum(1)
    return F.normalize(out, dim=-1)


def rerank(Z: torch.Tensor, pats: np.ndarray, method: str, p: dict) -> torch.Tensor:
    """Similarity matrix [n, n] for queries = gallery = rows of Z, own-patient items excluded per query."""
    n = Z.shape[0]
    S = Z @ Z.T
    same = torch.from_numpy(pats[:, None] == pats[None, :])
    elig = ~same
    if method == "BASE":
        return S.float()
    if method == "AQE":
        Q = expand(Z, S, elig, p["n"], p["a"])
        return (Q @ Z.T).float()
    if method == "DBA":
        # gallery augmentation must not use the query's patient either: done per query patient group
        out = torch.zeros(n, n, dtype=torch.float64)
        for pid in np.unique(pats):
            q = np.where(pats == pid)[0]
            g = np.where(pats != pid)[0]
            Zg = Z[g]
            Sg = Zg @ Zg.T
            eg = torch.from_numpy(pats[g][:, None] != pats[g][None, :])
            G = expand(Zg, Sg, eg, p["n"], p["a"])
            Sq = Z[q] @ Zg.T
            vq, iq = Sq.topk(p["n"], dim=1)
            Q = F.normalize(Z[q] + ((vq.clamp_min(0) ** p["a"])[..., None] * Zg[iq]).sum(1), dim=-1)
            out[np.ix_(q, g)] = Q @ G.T
        return out.float()
    # DIFF: manifold ranking on the gallery without the query's patient
    out = torch.zeros(n, n, dtype=torch.float64)
    k, alpha, gamma = p["k"], p["alpha"], p["gamma"]
    for pid in np.unique(pats):
        q = np.where(pats == pid)[0]
        g = np.where(pats != pid)[0]
        Sg = (Z[g] @ Z[g].T).clamp_min(0) ** gamma
        Sg.fill_diagonal_(0)
        eg = torch.from_numpy(pats[g][:, None] != pats[g][None, :])
        Sg = Sg * eg
        kk = min(k, len(g) - 1)
        top = Sg.topk(kk, dim=1).indices
        M = torch.zeros_like(Sg, dtype=torch.bool)
        M.scatter_(1, top, True)
        A = Sg * (M & M.T)
        d = A.sum(1).clamp_min(1e-12) ** -0.5
        Sn = d[:, None] * A * d[None, :]
        inv = torch.linalg.inv(torch.eye(len(g), dtype=torch.float64) - alpha * Sn)
        Sq = (Z[q] @ Z[g].T).clamp_min(0) ** gamma
        tq = Sq.topk(kk, dim=1).indices
        Y = torch.zeros_like(Sq)
        Y.scatter_(1, tq, Sq.gather(1, tq))
        f = Y @ inv.T
        # tie-break with the base similarity so that items outside the diffusion support keep their order
        out[np.ix_(q, g)] = f + 1e-6 * (Z[q] @ Z[g].T)
    return out.float()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    task = Task3()
    metas, vmetas = task.metas["train"], task.metas["val"]
    emb = torch.load(EMB, weights_only=False)
    vp = patients(vmetas)
    chosen = {}
    store, results = {}, []
    for method in ("BASE", "AQE", "DBA", "DIFF"):
        chosen[method] = []

        def fold_sim(k, held, method=method):
            e = emb[k]
            assert torch.equal(e["held_idx"], torch.from_numpy(held))
            Zh, Zv = concat(e["held"]), concat(e["val"])
            hp = patients([metas[i] for i in held])
            if method == "BASE":
                return rerank(Zh, hp, "BASE", {})
            best = max(GRIDS[method], key=lambda p: summarize(evaluate_sim(rerank(Zv, vp, method, p), vmetas).per_query, vmetas)["J"])
            chosen[method].append(best)
            return rerank(Zh, hp, method, best)
        pq = cv_evaluate(task, fold_sim)
        store[method] = pq
        s = summarize(pq, metas)
        results.append({"variant": method, "chosen": " | ".join(str(c) for c in chosen[method]), **s})
        print(method, chosen[method], {k: round(v, 4) for k, v in s.items()}, flush=True)
    comps = []
    for b in ("AQE", "DBA", "DIFF"):
        d = paired_j(store["BASE"]["ap_at_10"], store[b]["ap_at_10"], metas)
        comps.append({"system": b, "vs": "BASE", **{k: (f"[{x[0]:.4f}, {x[1]:.4f}]" if isinstance(x, tuple) else x) for k, x in d.items()}})
        print(b, "vs BASE", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in d.items() if not k.endswith("_ci")}, flush=True)
    write_rows(OUT / "cv_summary.csv", results)
    write_rows(OUT / "cv_paired.csv", comps)
    torch.save(store, OUT / "cv_per_query.pt")


if __name__ == "__main__":
    main()
