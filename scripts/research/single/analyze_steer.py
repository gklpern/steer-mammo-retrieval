"""Steering curves, trade-off fronts and BI-RADS leakage probes of single-model runs.

  python analyze_steer.py S3-STEER S3-AXIS S1-EMD-0.3 S1-EMD-1 S1-EMD-3 S0-FT-B S2-SUPCON S2-GRADED

For every tag (seed mean): the w-curve (J, MAD@5, BI-RADS top-1, CMMD pathology agreement) of models with a suspicion
readout, the plain-embedding point (w = 1) of all models, and the best J reachable at MAD@5 <= m (Pareto front of the
curve points). Leakage probe: patient-grouped 5-fold logistic regression of BI-RADS from z on VinDr test (balanced
accuracy), against a probe that sees only the true finding labels.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from ftlib import OUT_ROOT, birads_value  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
from task3 import Task3, targets  # noqa: E402

KEYS = ("J", "birads_mad5", "birads_top1", "path_macro_p5")


def seeds(tag: str) -> list[Path]:
    return sorted(p for p in (OUT_ROOT / tag).glob("seed*") if (p / "metrics.json").exists())


def curves(tag: str) -> dict[str, dict[float, dict[str, float]]]:
    """split -> w -> seed-mean metrics (only w = 1 for models without a suspicion readout)."""
    out: dict[str, dict[float, dict[str, list[float]]]] = {}
    for d in seeds(tag):
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        for split in ("val", "test", "cmmd"):
            pts = m.get(f"steer_{split}") or [{"w": 1.0, **{k: m[split][k] for k in KEYS if k in m[split]}}]
            for p in pts:
                acc = out.setdefault(split, {}).setdefault(p["w"], {})
                for k in KEYS:
                    if k in p:
                        acc.setdefault(k, []).append(p[k])
    return {s: {w: {k: float(np.mean(v)) for k, v in d.items()} for w, d in c.items()} for s, c in out.items()}


def ndcg_curve(tag: str, split: str, metas: list[dict[str, object]], ws: tuple[float, ...] = (1.0, 0.8, 0.6, 0.5, 0.4, 0.2, 0.0),
               sigma: float = 1.0, k: int = 10) -> dict[float, float]:
    """Seed-mean NDCG@k with graded gain R_w(q, g) = w * Jaccard + (1 - w) * K_BI-RADS, ranking by the model's sim_w
    (plain cosine for models without a suspicion readout). Measures how well one model follows a changing w."""
    from featlib import eligibility, label_matrix
    from ftlib import steer_sim
    from losses import birads_expectation, relevance_parts
    from task3 import L3

    y = label_matrix(metas, L3)
    b = torch.tensor([birads_value(m.get("birads")) for m in metas])
    jac, kb = relevance_parts(y, b, sigma)
    elig = eligibility(metas, metas)
    disc = 1.0 / torch.log2(torch.arange(2, k + 2).float())
    acc: dict[float, list[float]] = {}
    for d in seeds(tag):
        st = torch.load(d / "eval.pt", weights_only=False)[split]["emb"]
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        z = st["z"]
        susp, rho = None, sigma
        if "s" in st:
            susp, rho = st["s"], m["rho"]
        elif "birads" in st:
            susp = birads_expectation(st["birads"], m["args"]["birads_loss"])
        for w in ws:
            sim = z @ z.T if susp is None else steer_sim(z, susp.float(), w, rho)
            r = w * jac + (1 - w) * kb
            order = sim.masked_fill(~elig, float("-inf")).argsort(1, descending=True)[:, :k]
            dcg = (torch.gather(r, 1, order) * disc).sum(1)
            ideal = (r.masked_fill(~elig, -1.0).sort(1, descending=True).values[:, :k].clamp_min(0) * disc).sum(1)
            ok = ideal > 0
            acc.setdefault(w, []).append(float((dcg[ok] / ideal[ok]).mean()))
    return {w: float(np.mean(v)) for w, v in acc.items()}


RHO_GRID = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)


def tuned_curves(tag: str, metas: dict[str, list[dict[str, object]]], ws: tuple[float, ...] = (1.0, 0.8, 0.6, 0.5, 0.4, 0.2, 0.1),
                 sigma: float = 1.0) -> tuple[dict[str, dict[float, dict[str, float]]], list[float]]:
    """Post-hoc steering with the kernel bandwidth rho re-chosen on val (max mean NDCG_w over w), per seed.
    The fair version of post-hoc steering for models whose readout was not trained with the steer loss."""
    from featlib import eligibility, label_matrix
    from ftlib import retrieval_metrics, steer_sim
    from losses import birads_expectation, relevance_parts
    from task3 import L3

    rel, elig = {}, {}
    for sp, m in metas.items():
        rel[sp] = relevance_parts(label_matrix(m, L3), torch.tensor([birads_value(x.get("birads")) for x in m]), sigma)
        elig[sp] = eligibility(m, m)
    disc = 1.0 / torch.log2(torch.arange(2, 12).float())

    def nd(sim: torch.Tensor, r: torch.Tensor, el: torch.Tensor) -> float:
        order = sim.masked_fill(~el, float("-inf")).argsort(1, descending=True)[:, :10]
        dcg = (torch.gather(r, 1, order) * disc).sum(1)
        ideal = (r.masked_fill(~el, -1.0).sort(1, descending=True).values[:, :10].clamp_min(0) * disc).sum(1)
        ok = ideal > 0
        return float((dcg[ok] / ideal[ok]).mean())

    acc: dict[str, dict[float, dict[str, list[float]]]] = {}
    chosen = []
    for d in seeds(tag):
        st = torch.load(d / "eval.pt", weights_only=False)
        mj = json.loads((d / "metrics.json").read_text(encoding="utf-8"))

        def readout(sp: str) -> tuple[torch.Tensor, torch.Tensor]:
            e = st[sp]["emb"]
            return e["z"], (e["s"].float() if "s" in e else birads_expectation(e["birads"], mj["args"]["birads_loss"]))

        zv, sv = readout("val")
        best = max(RHO_GRID, key=lambda rho: np.mean([nd(steer_sim(zv, sv, w, rho), w * rel["val"][0] + (1 - w) * rel["val"][1], elig["val"]) for w in ws]))
        chosen.append(best)
        for sp in metas:
            z, s = readout(sp)
            for w in ws:
                sim = steer_sim(z, s, w, best)
                sm, _ = retrieval_metrics(z, metas[sp], sim=sim)
                a = acc.setdefault(sp, {}).setdefault(w, {})
                for k in ("J", "birads_mad5", "birads_top1") + (("path_macro_p5",) if "path_macro_p5" in sm else ()):
                    a.setdefault(k, []).append(sm[k])
                a.setdefault("ndcg", []).append(nd(sim, w * rel[sp][0] + (1 - w) * rel[sp][1], elig[sp]))
    return {sp: {w: {k: float(np.mean(v)) for k, v in dd.items()} for w, dd in c.items()} for sp, c in acc.items()}, chosen


def knn_pathology_auc(tag: str, metas: list[dict[str, object]], ws: tuple[float, ...] = (1.0, 0.8, 0.5, 0.2), k: int = 10) -> dict[float, float]:
    """CMMD case-based diagnosis: P(malignant | q) = similarity-weighted malignant share of the top-k neighbours under
    sim_w (archive pathology, never used in training); seed-mean AUC against the query's biopsy result."""
    from featlib import eligibility
    from ftlib import auc, steer_sim
    from losses import birads_expectation

    mal = np.array([m["pathology"] == "Malignant" for m in metas])
    elig = eligibility(metas, metas)
    acc: dict[float, list[float]] = {}
    for d in seeds(tag):
        st = torch.load(d / "eval.pt", weights_only=False)["cmmd"]["emb"]
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        susp, rho = None, 1.0
        if "s" in st:
            susp, rho = st["s"], m["rho"]
        elif "birads" in st:
            susp = birads_expectation(st["birads"], m["args"]["birads_loss"])
        for w in ws:
            sim = st["z"] @ st["z"].T if susp is None else steer_sim(st["z"], susp.float(), w, rho)
            val, idx = sim.masked_fill(~elig, float("-inf")).topk(k, dim=1)
            wt = torch.softmax(val / 0.1, 1).numpy()
            p = (wt * mal[idx.numpy()]).sum(1)
            acc.setdefault(w, []).append(auc(p, mal))
    return {w: float(np.mean(v)) for w, v in acc.items()}


def best_j_at(c: dict[float, dict[str, float]], mad: float) -> float:
    ok = [p["J"] for p in c.values() if p["birads_mad5"] <= mad]
    return max(ok) if ok else float("nan")


def probe(tag: str) -> tuple[float, float]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold

    t = Task3()
    metas = t.metas["test"]
    b = np.array([birads_value(m["birads"]) for m in metas])
    y = targets(metas).numpy()
    groups = np.array([str(m["patient_id"]) for m in metas])
    res = []
    for d in seeds(tag):
        z = torch.load(d / "eval.pt", weights_only=False)["test"]["emb"]["z"].numpy()
        accs = []
        for feats in (z, y):
            pred = np.zeros_like(b)
            for tr, te in GroupKFold(5).split(feats, b, groups):
                clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(feats[tr], b[tr])
                pred[te] = clf.predict(feats[te])
            accs.append(balanced_accuracy_score(b, pred))
        res.append(accs)
    r = np.array(res)
    return float(r[:, 0].mean()), float(r[:, 1].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--ndcg", action="store_true")
    ap.add_argument("--knn-path", action="store_true")
    ap.add_argument("--tune-rho", action="store_true")
    ap.add_argument("--plot", default="")
    a = ap.parse_args()
    cs = {t: curves(t) for t in a.tags if seeds(t)}
    for split in ("val", "test", "cmmd"):
        print(f"\n== {split}: w-curves (seed mean)  J / MAD5 / Bt1" + (" / path5" if split == "cmmd" else ""))
        for tag, c in cs.items():
            cells = []
            for w in sorted(c[split], reverse=True):
                p = c[split][w]
                cells.append(f"w{w:.1f} {p['J']:.3f}/{p['birads_mad5']:.3f}/{p['birads_top1']:.3f}" + (f"/{p['path_macro_p5']:.3f}" if "path_macro_p5" in p else ""))
            print(f"{tag:12s} n={len(seeds(tag))}  " + "  ".join(cells))
        grid = (0.55, 0.5, 0.45, 0.4, 0.35) if split != "cmmd" else (0.75, 0.7, 0.65, 0.6, 0.55)
        print(f"-- {split}: best J with MAD5 <= m, m = {grid}")
        for tag, c in cs.items():
            print(f"{tag:12s} " + "  ".join(f"{best_j_at(c[split], m):.3f}" for m in grid))
    if a.ndcg:
        from external_cmmd import CMMD
        from task3 import L3

        t = Task3()
        cmm = [m for m in CMMD().metas if m["finding_categories"] in L3]
        for split, metas in (("val", t.metas["val"]), ("test", t.metas["test"]), ("cmmd", cmm)):
            print(f"\n== {split}: NDCG@10 with graded gain R_w (seed mean), w = 1, .8, .6, .5, .4, .2, 0")
            for tag in cs:
                nd = ndcg_curve(tag, split, metas)
                print(f"{tag:12s} " + "  ".join(f"{v:.4f}" for v in nd.values()) + f"   mean {np.mean(list(nd.values())):.4f}")
    if a.tune_rho:
        from external_cmmd import CMMD
        from task3 import L3

        t = Task3()
        mt = {"val": t.metas["val"], "test": t.metas["test"], "cmmd": [m for m in CMMD().metas if m["finding_categories"] in L3]}
        for tag in cs:
            if "steer_val" not in json.loads((seeds(tag)[0] / "metrics.json").read_text(encoding="utf-8")):
                continue
            c, chosen = tuned_curves(tag, mt)
            print(f"\n== {tag}: post-hoc steering with rho chosen on val {chosen}  (J / MAD5 / Bt1 / NDCG_w [/ path5])")
            for sp in mt:
                print(f"{sp:5s} " + "  ".join(f"w{w:.1f} {p['J']:.3f}/{p['birads_mad5']:.3f}/{p['birads_top1']:.3f}/{p['ndcg']:.3f}"
                                          + (f"/{p['path_macro_p5']:.3f}" if "path_macro_p5" in p else "") for w, p in c[sp].items()))
    if a.knn_path:
        from external_cmmd import CMMD
        from task3 import L3

        cmm = [m for m in CMMD().metas if m["finding_categories"] in L3]
        print("\n== CMMD case-based malignancy AUC (top-10 neighbours' biopsy results), w = 1, .8, .5, .2")
        for tag in cs:
            r = knn_pathology_auc(tag, cmm)
            print(f"{tag:12s} " + "  ".join(f"{v:.4f}" for v in r.values()))
    if a.probe:
        print("\n== BI-RADS leakage probe (VinDr test, balanced accuracy): z  |  true finding labels only")
        for tag in cs:
            pz, py = probe(tag)
            print(f"{tag:12s} {pz:.3f} | {py:.3f}")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for ax, split in zip(axes, ("val", "test", "cmmd")):
            for tag, c in cs.items():
                ws = sorted(c[split], reverse=True)
                ax.plot([c[split][w]["birads_mad5"] for w in ws], [c[split][w]["J"] for w in ws], marker="o", ms=3, label=tag)
            ax.set_xlabel("BI-RADS MAD@5 (lower = closer suspicion)")
            ax.set_ylabel("finding J")
            ax.set_title(split)
            ax.invert_xaxis()
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        Path(a.plot).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.plot, dpi=130)
        print("saved", a.plot)


if __name__ == "__main__":
    main()
