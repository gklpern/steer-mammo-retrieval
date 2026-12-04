"""Numbers of the paper (paper/midl2027/steer; first written for an earlier draft, v4). Every table row, and every number the text quotes, is computed here from result
files; nothing is typed by hand.

  python paper_v4_export.py embed    # GPU, after training: plain + mirrored embeddings of the STEER seeds and the soups
  python paper_v4_export.py tables   # CPU: metrics, steering curves and paired bootstraps
                                     #   -> paper/midl2027/steer/tables/*.tex and results/research_2026_09/single/paper_v4/numbers.json

Systems (VinDr val/test; CMMD zero-shot, never used for training or selection):
  single runs  eval.pt of every seed (plain embeddings at the val-selected epoch): S0-FROZEN-B, S0-FT-B, S2-SUPCON,
               S1-EMD-1, S3-AXIS, S3-STEER, S9b-KDRAW and the ablations; S15-YOTO (loss-conditional baseline) stores
               one conditioned embedding z(w) per grid w, used at that w (no suspicion readout)
  soups        one merged model each (soup_eval.make_soup, uniform merge of the LoRA updates and heads):
               S7 = S3-STEER s42 + S7-SOUP-I42 {123, 2026, 7, 99}; S13 = S9b-KDRAW s42 + S13-KDSOUP-I42 {123, 2026, 7, 99}
  test time    flip TTA (z averaged then l2-normalised, s averaged) and steer-alphaQE with (n, alpha) chosen on VinDr val
               per w by J + NDCG_w (rerank_steer.GRID), as in final_system.py and soup_final.py
  reference    the 9-encoder committee W3-C+AQE of the previous phase (per-query AP from task3/exp42b_final_ccp)
Post-hoc steering of models trained without the steer loss (AXIS: s; EMD: expected BI-RADS of the head) uses the kernel
bandwidth chosen on val (analyze_steer.tuned_curves rule: max mean NDCG_w over w), the fair version of post-hoc steering.
Statistics: patient-cluster paired bootstrap (5000 resamples, seed 2026) on seed-mean per-query values; AUC differences
are bootstrapped over the same patient clusters.
"""
from __future__ import annotations

import copy
import csv
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent))
from ftlib import OUT_ROOT, auc, birads_value, retrieval_metrics, steer_sim  # noqa: E402
from losses import birads_expectation, relevance_parts  # noqa: E402
from rerank_steer import GRID, expand, ndcg  # noqa: E402

warnings.filterwarnings("ignore", message="Mean of empty slice")  # per-query NDCG is NaN where nothing is relevant

sys.path.append(str(Path(__file__).resolve().parents[1]))
from cmmd_split import cmmd_halves  # noqa: E402
from external_cmmd import CMMD  # noqa: E402
from featlib import eligibility, label_matrix  # noqa: E402
from task3 import L3, OUT_ROOT as T3, Task3, paired_j  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "paper" / "midl2027" / "steer"
EXP = OUT_ROOT / "paper_v4"
SPLITS = ("val", "test", "cmmd")
W_GRID = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0)
NDCG_WS = (1.0, 0.8, 0.6, 0.5, 0.4, 0.2, 0.0)          # analyze_steer.ndcg_curve grid (mean graded NDCG)
RHO_GRID = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)
SOUPS = {
    "S7": ["S3-STEER/seed42", "S7-SOUP-I42/seed123", "S7-SOUP-I42/seed2026", "S7-SOUP-I42/seed7", "S7-SOUP-I42/seed99"],
    "S13": ["S9b-KDRAW/seed42", "S13-KDSOUP-I42/seed123", "S13-KDSOUP-I42/seed2026", "S13-KDSOUP-I42/seed7", "S13-KDSOUP-I42/seed99"],
}
TTA_TAGS = ("S3-STEER",)
ITERS = 5000
# ablation runs (paired against STEER; the KD weights against S9b-KDRAW) and their table labels
ABLATIONS = [("S4L-NODES", "+ frozen region nodes"), ("S5-LOC", "+ box-refinement head"), ("S6-ADV", "+ scanner-adversarial"),
             ("S3-STEER-L", "DINOv2-L encoder"), ("S8-BAL", "class-balanced sampling"), ("S12-EMA", "weight EMA in one run"),
             ("S3-STEER-EMD", "+ BI-RADS head on $z$"), ("S9c-KD01", "KD weight 0.1"), ("S9c-KD10", "KD weight 1.0"),
             ("S14-FAAUX", "+ focal-asymmetry lesions")]


# ----------------------------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------------------------

def load_metas() -> dict[str, list[dict[str, object]]]:
    t = Task3()
    cm = [m for m in CMMD().metas if m["finding_categories"] in L3]
    return {"train": t.metas["train"], "val": t.metas["val"], "test": t.metas["test"], "cmmd": cm}


def eval_arrays() -> dict[str, np.ndarray]:
    """The tight 224 crops used for every evaluation (same as ftlib.Data.eval_u8, without the GPU training windows)."""
    from rcache import CACHE
    t = Task3()
    tight = np.load(CACHE / "tight_224.npy", mmap_mode="r")
    out = {sp: np.asarray(tight[t.idx[sp]]) for sp in ("val", "test")}
    cm = CMMD()
    keep = [i for i, m in enumerate(cm.metas) if m["finding_categories"] in L3]
    out["cmmd"] = cm.array("tight_224")[keep]
    return out


def seed_dirs(tag: str) -> list[Path]:
    return sorted(p for p in (OUT_ROOT / tag).glob("seed*") if (p / "eval.pt").exists() and (p / "metrics.json").exists())


# ----------------------------------------------------------------------------------------------------------------------
# embedding (GPU)
# ----------------------------------------------------------------------------------------------------------------------

def embed_both(net, u8: dict[str, np.ndarray], dev: torch.device) -> dict[str, dict[str, dict[str, torch.Tensor]]]:
    from ftlib import embed
    out = {}
    for view, f in (("plain", lambda a: a), ("flip", lambda a: np.ascontiguousarray(a[:, :, ::-1]))):
        out[view] = {}
        for sp, a in u8.items():
            e = embed(net, f(a), dev)
            out[view][sp] = {"z": e["z"].float().cpu(), "s": e["s"].float().cpu()}
    return out


def cmd_embed() -> None:
    from embed_run import load_net
    from soup_eval import build, make_soup

    dev = torch.device("cuda")
    u8 = eval_arrays()
    (EXP / "emb").mkdir(parents=True, exist_ok=True)
    for tag in TTA_TAGS:
        for d in seed_dirs(tag):
            net, _ = load_net(tag, int(d.name[4:]), dev)
            res = embed_both(net, u8, dev)
            res["rho"] = float(net.rho())
            torch.save(res, EXP / "emb" / f"{tag}_{d.name}.pt")
            print("saved", tag, d.name, flush=True)
            del net
            torch.cuda.empty_cache()
    for name, ing in SOUPS.items():
        dirs = [OUT_ROOT / x for x in ing]
        a0 = json.loads((dirs[0] / "metrics.json").read_text(encoding="utf-8"))["args"]
        net = make_soup(build(a0, dev), [torch.load(x / "trainable_best.pt", weights_only=False) for x in dirs], "merge").eval()
        res = embed_both(net, u8, dev)
        res["rho"] = float(net.rho())
        res["ingredients"] = ing
        torch.save(res, EXP / "emb" / f"soup_{name}.pt")
        print("saved soup", name, flush=True)
        del net
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------------
# metrics (CPU)
# ----------------------------------------------------------------------------------------------------------------------

class Ctx:
    def __init__(self) -> None:
        self.metas = load_metas()
        self.rel, self.elig, self.mal, self.birads, self.y = {}, {}, {}, {}, {}
        for sp in SPLITS:
            m = self.metas[sp]
            self.y[sp] = label_matrix(m, L3)
            self.birads[sp] = torch.tensor([birads_value(x.get("birads")) for x in m])
            self.rel[sp] = relevance_parts(self.y[sp], self.birads[sp], 1.0)
            self.elig[sp] = eligibility(m, m)
        self.mal = np.array([x["pathology"] == "Malignant" for x in self.metas["cmmd"]])
        self.halves = cmmd_halves()


def rank_metrics(pq: dict[str, np.ndarray], y: np.ndarray) -> dict[str, float]:
    """R@1/5/10, P@5/10, macro P@5 (mean over findings of the P@5 of their queries), BI-RADS P@5 (AGENTS.md list)."""
    out = {"R1": np.nanmean(pq["recall_at_1"]), "R5": np.nanmean(pq["recall_at_5"]), "R10": np.nanmean(pq["recall_at_10"]),
           "P5": np.nanmean(pq["precision_at_5"]), "P10": np.nanmean(pq["precision_at_10"]), "Bp5": np.nanmean(pq["birads_p5"])}
    out["mP5"] = np.mean([np.nanmean(pq["precision_at_5"][y[:, c]]) for c in range(y.shape[1])])
    return {k: float(v) for k, v in out.items()}


def knn_score(sim: torch.Tensor, elig: torch.Tensor, mal: np.ndarray, k: int = 10) -> np.ndarray:
    """Case-based malignancy score: softmax(sim / .1)-weighted malignant share of the top-k eligible neighbours."""
    val, idx = sim.masked_fill(~elig, float("-inf")).topk(k, dim=1)
    wt = torch.softmax(val / 0.1, 1).numpy()
    return (wt * mal[idx.numpy()]).sum(1)


def ndcg_rows(sim: torch.Tensor, r: torch.Tensor, elig: torch.Tensor, k: int = 10) -> np.ndarray:
    """Per-query graded NDCG@k with relevance r (rerank_steer.ndcg before its mean; NaN where nothing eligible is relevant)."""
    disc = 1.0 / torch.log2(torch.arange(2, k + 2).float())
    order = sim.masked_fill(~elig, float("-inf")).argsort(1, descending=True)[:, :k]
    dcg = (torch.gather(r, 1, order) * disc).sum(1)
    ideal = (r.masked_fill(~elig, -1.0).sort(1, descending=True).values[:, :k].clamp_min(0) * disc).sum(1)
    out = torch.full((len(r),), float("nan"))
    ok = ideal > 0
    out[ok] = (dcg[ok] / ideal[ok]).float()
    return out.numpy()


def score(ctx: Ctx, sp: str, z: torch.Tensor, s: torch.Tensor | None, rho: float, w: float, aqe: dict | None = None
          ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """All metrics of one ranking (similarity sim_w, optionally after steer-alphaQE)."""
    if aqe is not None:
        sim = expand(z, s, w, rho, ctx.elig[sp], **aqe)
    elif s is None or w == 1.0:
        sim = z @ z.T
    else:
        sim = steer_sim(z, s, w, rho)
    m, pq = retrieval_metrics(z, ctx.metas[sp], sim=sim)
    jac, kb = ctx.rel[sp]
    nd = ndcg_rows(sim, w * jac + (1 - w) * kb, ctx.elig[sp])
    out = {"J": m["J"], "mAP": m["map_at_10"], "macro": m["macro_map_at_10"], "Mass": m["ap_Mass"],
           "Calc": m["ap_Suspicious Calcification"], "AD": m["ap_Architectural Distortion"], "MAD5": m["birads_mad5"],
           "Bt1": m["birads_top1"], "NDCG": float(np.nanmean(nd))}
    out.update(rank_metrics(pq, ctx.y[sp].numpy() > 0))
    per = {"ap": pq["ap_at_10"], "mad5": pq["birads_mad5"], "ndcg": nd}
    if sp == "cmmd":
        out["path5"] = m["path_macro_p5"]
        per["path5"] = pq["path_agree5"]
        per["knn"] = knn_score(sim, ctx.elig[sp], ctx.mal)
        out["kNN_AUC"] = auc(per["knn"], ctx.mal)
    return out, per


def choose_aqe(ctx: Ctx, z: torch.Tensor, s: torch.Tensor, rho: float, w: float) -> dict:
    """(n, alpha) of steer-alphaQE chosen on VinDr val by J + NDCG_w (final_system.py rule)."""
    jac, kb = ctx.rel["val"]

    def obj(p: dict) -> float:
        sim = expand(z, s, w, rho, ctx.elig["val"], **p)
        return retrieval_metrics(z, ctx.metas["val"], sim=sim)[0]["J"] + ndcg(sim, w * jac + (1 - w) * kb, ctx.elig["val"])
    return max(GRID, key=obj)


def choose_rho(ctx: Ctx, z: torch.Tensor, s: torch.Tensor) -> float:
    """Kernel bandwidth for post-hoc steering, chosen on val (analyze_steer.tuned_curves rule)."""
    jac, kb = ctx.rel["val"]
    return max(RHO_GRID, key=lambda r: np.mean([ndcg(steer_sim(z, s, w, r), w * jac + (1 - w) * kb, ctx.elig["val"])
                                                for w in (1.0, 0.8, 0.6, 0.5, 0.4, 0.2, 0.1)]))


class Run:
    """One trained model (a seed or a soup): embeddings per split (z, s), bandwidth rho, and how rho was set."""

    def __init__(self, emb: dict[str, dict[str, torch.Tensor]], rho: float, readout: str) -> None:
        self.emb, self.rho, self.readout = emb, rho, readout

    def zs(self, sp: str, w: float = 1.0) -> tuple[torch.Tensor, torch.Tensor | None]:
        e = self.emb[sp]
        if "zw" in e:  # S15 YOTO baseline: the network is conditioned on w, so each w has its own embedding
            return e["zw"][round(float(w), 1)], None
        return e["z"], e.get("s")


def runs_of_tag(ctx: Ctx, tag: str, tune: bool = True) -> list[Run]:
    out = []
    for d in seed_dirs(tag):
        st = torch.load(d / "eval.pt", weights_only=False)
        mj = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        emb, readout = {}, "none"
        for sp in SPLITS:
            e = st[sp]["emb"]
            emb[sp] = {"z": e["z"].float()}
            if "zw" in st[sp]:
                emb[sp]["zw"], readout = {round(float(w), 1): v.float() for w, v in st[sp]["zw"].items()}, "z(w)"
            elif "s" in e:
                emb[sp]["s"], readout = e["s"].float(), "s"
            elif "birads" in e:
                emb[sp]["s"], readout = birads_expectation(e["birads"], mj["args"]["birads_loss"]).float(), "E[B]"
        rho = float(mj["rho"]) if readout == "s" else 1.0
        trained = mj["args"].get("con") == "steer"
        if readout not in ("none", "z(w)") and not trained and tune:
            rho = choose_rho(ctx, emb["val"]["z"], emb["val"]["s"])
            readout += " (rho tuned on val)"
        out.append(Run(emb, rho, readout))
    return out


def runs_from_dirs(dirs: list[str]) -> list[Run]:
    out = []
    for x in dirs:
        d = OUT_ROOT / x
        st = torch.load(d / "eval.pt", weights_only=False)
        mj = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        out.append(Run({sp: {"z": st[sp]["emb"]["z"].float(), "s": st[sp]["emb"]["s"].float()} for sp in SPLITS}, float(mj["rho"]), "s"))
    return out


def runs_from_emb(path: Path, view: str) -> list[Run]:
    e = torch.load(path, weights_only=False)
    if view == "plain":
        emb = e["plain"]
    else:
        emb = {sp: {"z": F.normalize(e["plain"][sp]["z"] + e["flip"][sp]["z"], dim=-1),
                    "s": (e["plain"][sp]["s"] + e["flip"][sp]["s"]) / 2} for sp in SPLITS}
    return [Run(emb, float(e["rho"]), "s")]


def evaluate(ctx: Ctx, runs: list[Run], w: float = 1.0, aqe: bool = False, splits: tuple[str, ...] = ("val", "test", "cmmd")
             ) -> dict[str, dict]:
    """Seed-mean metrics (and SD of J) and seed-mean per-query arrays of a system at one w."""
    res = {}
    for sp in splits:
        mets, pers, choices = [], [], []
        for r in runs:
            z, s = r.zs(sp, w)
            p = None
            if aqe:
                zv, sv = r.zs("val")
                p = choose_aqe(ctx, zv, sv, r.rho, w)
                choices.append(p)
            m, pq = score(ctx, sp, z, s, r.rho, w, p)
            mets.append(m)
            pers.append(pq)
        agg = {k: float(np.mean([m[k] for m in mets])) for k in mets[0]}
        agg["J_sd"] = float(np.std([m["J"] for m in mets])) if len(mets) > 1 else float("nan")
        agg["n_runs"] = len(mets)
        if choices:
            agg["aqe"] = choices
        per = {k: np.nanmean(np.stack([p[k] for p in pers]), 0) for k in pers[0]}
        if "knn" in pers[0]:
            per["knn_runs"] = np.stack([p["knn"] for p in pers])  # AUC is not linear: keep the scores of every run
        res[sp] = {"m": agg, "per": per}
    return res


def s_auc(ctx: Ctx, runs: list[Run]) -> dict[str, float]:
    """Zero-shot malignancy AUC of the suspicion readout on CMMD: per run (mean, sd), within BI-RADS 4, and by finding."""
    a = [auc(r.zs("cmmd")[1].numpy(), ctx.mal) for r in runs]
    b = ctx.birads["cmmd"].numpy()
    in4 = b == 4
    a4 = [auc(r.zs("cmmd")[1].numpy()[in4], ctx.mal[in4]) for r in runs]
    y = ctx.y["cmmd"].numpy() > 0
    out = {"auc": float(np.mean(a)), "auc_sd": float(np.std(a)), "auc_birads4": float(np.mean(a4)), "n_birads4": int(in4.sum()),
           "malignant_share_birads4": float(ctx.mal[in4].mean())}
    for c, lab in enumerate(("Mass", "Calc", "AD")):
        out[f"auc_{lab}"] = float(np.mean([auc(r.zs("cmmd")[1].numpy()[y[:, c]], ctx.mal[y[:, c]]) for r in runs]))
        out[f"n_{lab}"] = int(y[:, c].sum())
    return out


# ----------------------------------------------------------------------------------------------------------------------
# paired statistics
# ----------------------------------------------------------------------------------------------------------------------

def _clusters(metas: list[dict[str, object]]) -> tuple[np.ndarray, int]:
    pats = np.array([str(m["patient_id"]) for m in metas])
    _, inv = np.unique(pats, return_inverse=True)
    return inv, int(inv.max()) + 1


def paired_mean(a: np.ndarray, b: np.ndarray, metas: list[dict[str, object]]) -> dict[str, float]:
    """Patient-cluster paired bootstrap of mean(b) - mean(a) for a per-query metric (same draws as task3.paired_j)."""
    inv, P = _clusters(metas)
    ok = np.isfinite(a) & np.isfinite(b)
    n = np.bincount(inv[ok], minlength=P).astype(float)
    sa = np.bincount(inv[ok], weights=a[ok], minlength=P)
    sb = np.bincount(inv[ok], weights=b[ok], minlength=P)
    draws = np.random.default_rng(2026).integers(0, P, size=(ITERS, P))
    d = (sb[draws].sum(1) - sa[draws].sum(1)) / n[draws].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"d": float((sb.sum() - sa.sum()) / n.sum()), "ci": (float(lo), float(hi)), "p": float(max(p, 1 / ITERS))}


def paired_macro(a: np.ndarray, b: np.ndarray, groups: np.ndarray, metas: list[dict[str, object]]) -> dict[str, float]:
    """Patient-cluster paired bootstrap of a class-macro mean (mean over the columns of the bool matrix groups of the
    per-group mean), e.g. pathology agreement averaged over benign and malignant queries (path_macro_p5)."""
    inv, P = _clusters(metas)
    ok = np.isfinite(a) & np.isfinite(b)
    n = np.stack([np.bincount(inv[ok & g], minlength=P) for g in groups.T]).astype(float)
    sa = np.stack([np.bincount(inv[ok & g], weights=a[ok & g], minlength=P) for g in groups.T])
    sb = np.stack([np.bincount(inv[ok & g], weights=b[ok & g], minlength=P) for g in groups.T])
    draws = np.random.default_rng(2026).integers(0, P, size=(ITERS, P))
    den = np.maximum(n[:, draws].sum(-1), 1)
    d = ((sb[:, draws].sum(-1) - sa[:, draws].sum(-1)) / den).mean(0)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    full = ((sb.sum(1) - sa.sum(1)) / np.maximum(n.sum(1), 1)).mean()
    return {"d": float(full), "ci": (float(lo), float(hi)), "p": float(max(p, 1 / ITERS))}


def paired_auc(sa: np.ndarray, sb: np.ndarray, pos: np.ndarray, metas: list[dict[str, object]], iters: int = 2000) -> dict[str, float]:
    """Patient-cluster paired bootstrap of the run-mean AUC difference: mean_r AUC(sb[r]) - mean_r AUC(sa[r]).
    sa, sb: [runs, n] scores (a soup or the committee is one run), so the statistic matches the run-mean AUC of the tables."""
    sa, sb = np.atleast_2d(sa), np.atleast_2d(sb)
    inv, P = _clusters(metas)
    members = [np.where(inv == p)[0] for p in range(P)]
    rng = np.random.default_rng(2026)

    def stat(idx: np.ndarray) -> float:
        return float(np.mean([auc(r[idx], pos[idx]) for r in sb]) - np.mean([auc(r[idx], pos[idx]) for r in sa]))

    d = np.empty(iters)
    for i in range(iters):
        d[i] = stat(np.concatenate([members[p] for p in rng.integers(0, P, P)]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"d": stat(np.arange(len(pos))), "ci": (float(lo), float(hi)), "p": float(max(p, 1 / iters))}


def compare(ctx: Ctx, ref: dict, cur: dict) -> dict[str, dict]:
    out = {}
    for sp in ("val", "test", "cmmd"):
        if sp not in ref or sp not in cur:
            continue
        d = paired_j(ref[sp]["per"]["ap"], cur[sp]["per"]["ap"], ctx.metas[sp])
        row = {"dJ": d["dJ"], "dJ_ci": d["dJ_ci"], "dJ_p": d["dJ_p"], "dmAP": d["dmAP"], "dmAP_p": d["dmAP_p"],
               "dmacro": d["dmacro"], "dmacro_p": d["dmacro_p"]}
        if "mad5" in ref[sp]["per"] and "mad5" in cur[sp]["per"]:
            m = paired_mean(ref[sp]["per"]["mad5"], cur[sp]["per"]["mad5"], ctx.metas[sp])
            row.update({"dMAD5": m["d"], "dMAD5_p": m["p"]})
        if "ndcg" in ref[sp]["per"] and "ndcg" in cur[sp]["per"]:
            m = paired_mean(ref[sp]["per"]["ndcg"], cur[sp]["per"]["ndcg"], ctx.metas[sp])
            row.update({"dNDCG": m["d"], "dNDCG_p": m["p"]})
        if sp == "cmmd" and "knn" in ref[sp]["per"] and "knn" in cur[sp]["per"]:
            a = paired_auc(ref[sp]["per"]["knn_runs"], cur[sp]["per"]["knn_runs"], ctx.mal, ctx.metas[sp])
            groups = np.stack([~ctx.mal, ctx.mal], 1)
            m = paired_macro(ref[sp]["per"]["path5"], cur[sp]["per"]["path5"], groups, ctx.metas[sp])
            row.update({"dkNN_AUC": a["d"], "dkNN_AUC_p": a["p"], "dpath5": m["d"], "dpath5_p": m["p"]})
        out[sp] = row
    return out


def committee(ctx: Ctx) -> dict[str, dict]:
    fin = {}
    for fn in ("per_query_a.pt", "per_query_b.pt"):  # W3-C+AQE is in _a; _b (SAP2 systems) is optional
        if fn == "per_query_a.pt" or (T3 / "exp42b_final_ccp" / fn).exists():
            fin.update(torch.load(T3 / "exp42b_final_ccp" / fn, weights_only=False))
    res = {}
    y = {sp: ctx.y[sp].numpy() > 0 for sp in ("test", "cmmd")}
    for sp in ("test", "cmmd"):
        ap = fin["W3-C+AQE"][sp]["ap_at_10"]
        cls = [float(np.nanmean(ap[y[sp][:, c]])) for c in range(3)]
        m = {"mAP": float(np.nanmean(ap)), "macro": float(np.mean(cls)), "Mass": cls[0], "Calc": cls[1], "AD": cls[2],
             "Bt1": float(np.nanmean(fin["W3-C+AQE"][sp]["birads_top1"]))}
        m["J"] = 0.5 * (m["mAP"] + m["macro"])
        m.update(rank_metrics(fin["W3-C+AQE"][sp], y[sp]))
        res[sp] = {"m": m, "per": {"ap": ap}}
    # metrics exp42b never stored (MAD@5, Path@5, kNN-AUC), from the identical re-run of committee_extra.py
    ex_path = T3 / "exp42b_final_ccp" / "extra_W3-C+AQE.pt"
    if ex_path.exists():
        ex = torch.load(ex_path, weights_only=False)
        for sp in ("test", "cmmd"):
            res[sp]["per"]["mad5"] = np.nanmean(ex[sp]["mad5"], 0)
            res[sp]["m"]["MAD5"] = float(np.nanmean(res[sp]["per"]["mad5"]))
        c = ex["cmmd"]
        res["cmmd"]["per"].update({"path5": np.nanmean(c["path5"], 0), "knn": np.nanmean(c["knn"], 0), "knn_runs": c["knn"]})
        groups = np.stack([~ctx.mal, ctx.mal], 1)
        res["cmmd"]["m"]["path5"] = float(np.mean([res["cmmd"]["per"]["path5"][g].mean() for g in groups.T]))
        res["cmmd"]["m"]["kNN_AUC"] = float(np.mean([auc(k, ctx.mal) for k in c["knn"]]))
    return res


# ----------------------------------------------------------------------------------------------------------------------
# LaTeX helpers
# ----------------------------------------------------------------------------------------------------------------------

def f3(x: float) -> str:
    return "--" if x is None or not np.isfinite(x) else f"{x:.3f}"


def fd(x: float) -> str:
    return "--" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def fp(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def fj(m: dict) -> str:
    """J with its SD over runs below it (\\ms macro) when there are several runs."""
    if m.get("n_runs", 1) > 1 and np.isfinite(m.get("J_sd", float("nan"))):
        return f"\\ms{{{m['J']:.3f}}}{{{m['J_sd']:.3f}}}"
    return f3(m["J"])


def curve(ctx: Ctx, runs: list[Run], splits: tuple[str, ...] = ("val", "test", "cmmd")) -> dict[str, dict[str, dict]]:
    out = {}
    for sp in splits:
        out[sp] = {}
        for w in W_GRID:
            e = evaluate(ctx, runs, w=w, splits=(sp,))[sp]["m"]
            out[sp][f"{w:.1f}"] = {k: v for k, v in e.items() if k != "aqe"}
    return out


def mean_ndcg(c: dict[str, dict]) -> float:
    return float(np.mean([c[f"{w:.1f}"]["NDCG"] for w in NDCG_WS]))


def cmd_tables() -> None:
    ctx = Ctx()
    EXP.mkdir(parents=True, exist_ok=True)
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    N: dict[str, object] = {}

    # --- systems -------------------------------------------------------------------------------------------------------
    single = {"frozen": "S0-FROZEN-B", "ft": "S0-FT-B", "supcon": "S2-SUPCON", "emd": "S1-EMD-1", "axis": "S3-AXIS",
              "steer": "S3-STEER", "kd": "S9b-KDRAW", "graded": "S2-GRADED", "emd03": "S1-EMD-0.3", "emd3": "S1-EMD-3",
              "yoto": "S15-YOTO", "yoto_last": "S15-YOTO-LAST"}
    single = {k: t for k, t in single.items() if seed_dirs(t)}
    runs = {k: runs_of_tag(ctx, t) for k, t in single.items()}
    runs["axis_own"] = runs_of_tag(ctx, "S3-AXIS", tune=False)
    runs["s7_ingr"] = runs_from_dirs(SOUPS["S7"])
    runs["s13_ingr"] = runs_from_dirs(SOUPS["S13"])
    emb_dir = EXP / "emb"
    have_emb = (emb_dir / "soup_S7.pt").exists() and (emb_dir / "soup_S13.pt").exists()
    if have_emb:
        runs["s7"] = runs_from_emb(emb_dir / "soup_S7.pt", "plain")
        runs["s13"] = runs_from_emb(emb_dir / "soup_S13.pt", "plain")
        runs["s7_tta"] = runs_from_emb(emb_dir / "soup_S7.pt", "tta")
        runs["s13_tta"] = runs_from_emb(emb_dir / "soup_S13.pt", "tta")
        runs["steer_tta"] = [r for d in seed_dirs("S3-STEER") for r in runs_from_emb(emb_dir / f"S3-STEER_{d.name}.pt", "tta")]
    else:
        print("WARNING: no soup/TTA embeddings yet (run `embed` after training); soup rows are skipped")
    N["readout"] = {k: sorted({r.readout for r in v}) for k, v in runs.items()}
    N["rho"] = {k: [r.rho for r in v] for k, v in runs.items()}

    sysres: dict[str, dict] = {}
    base_keys = [k for k in ("frozen", "ft", "supcon", "graded", "yoto", "yoto_last", "emd03", "emd", "emd3", "axis", "steer", "kd") if k in runs]
    for k in base_keys + ["s7_ingr", "s13_ingr"] + (["s7", "s13"] if have_emb else []):
        sysres[k] = evaluate(ctx, runs[k], w=1.0)
    if have_emb:
        sysres["steer_final"] = evaluate(ctx, runs["steer_tta"], w=1.0, aqe=True)
        sysres["s7_final"] = evaluate(ctx, runs["s7_tta"], w=1.0, aqe=True)
        sysres["s13_final"] = evaluate(ctx, runs["s13_tta"], w=1.0, aqe=True)
        sysres["s7_tta"] = evaluate(ctx, runs["s7_tta"], w=1.0)
        sysres["s13_tta"] = evaluate(ctx, runs["s13_tta"], w=1.0)
        sysres["s7_aqe"] = evaluate(ctx, runs["s7"], w=1.0, aqe=True)
        sysres["s13_aqe"] = evaluate(ctx, runs["s13"], w=1.0, aqe=True)
        for k in ("steer_final", "s7_final", "s13_final"):
            sysres[f"{k}_w05"] = evaluate(ctx, runs[{"steer_final": "steer_tta", "s7_final": "s7_tta", "s13_final": "s13_tta"}[k]], w=0.5, aqe=True)
    sysres["committee"] = committee(ctx)
    ex_path = T3 / "exp42b_final_ccp" / "extra_W3-C+AQE.pt"
    if ex_path.exists():  # how closely the re-run reproduces the stored committee (J from the same per-query AP)
        N["committee_repro"] = torch.load(ex_path, weights_only=False)["repro"]
    N["systems"] = {k: {sp: v[sp]["m"] for sp in v} for k, v in sysres.items()}

    # --- steering curves (w grid) and the suspicion axis ----------------------------------------------------------------
    curves = {}
    for k in ("steer", "axis", "axis_own", "emd", "kd") + tuple(k for k in ("yoto", "yoto_last") if k in runs) + (("s7", "s13") if have_emb else ()):
        curves[k] = curve(ctx, runs[k])
    N["curves"] = curves
    N["ndcg_mean"] = {k: {sp: mean_ndcg(c[sp]) for sp in c} for k, c in curves.items()}
    # does the dial change the ranking? share of the top-5 at w that is not in the top-5 at w = 1 (S15 YOTO vs STEER)
    N["dial_change"] = {k: {sp: {f"{w:.1f}": top5_change(ctx, runs[k], sp, w) for w in (0.8, 0.5, 0.2)} for sp in ("test", "cmmd")}
                        for k in ("steer", "kd", "axis", "yoto", "yoto_last") if k in runs}
    N["yoto_cos01"] = {k: {sp: float(np.mean([(r.zs(sp, 0.0)[0] * r.zs(sp, 1.0)[0]).sum(1).mean().item() for r in runs[k]]))
                           for sp in ("test", "cmmd")} for k in ("yoto", "yoto_last") if k in runs}
    # --- reviewer diagnostics (2026-10-03) -------------------------------------------------------------------------
    # (a) how close each model's similarity is to the target relevance R_w: KL(q_w || p_w) of L_steer over eligible pairs,
    #     also relative to a constant similarity (ratio 1 = no better than a random ranking); (b) graded NDCG@10 along w
    diag = [k for k in ("ft", "graded", "yoto", "emd", "axis", "steer", "kd") if k in runs]
    N["align"] = {k: {sp: {f"{w:.1f}": align_kl(ctx, runs[k], sp, w) for w in W_GRID if w > 0} for sp in ("test", "cmmd")}
                  for k in diag}
    N["ndcg_w"] = {k: {sp: {f"{w:.1f}": evaluate(ctx, runs[k], w=w, splits=(sp,))[sp]["m"]["NDCG"] for w in (1.0, 0.5, 0.2)}
                       for sp in ("test", "cmmd")} for k in diag}
    # (c) bandwidth sensitivity of the dial: STEER with its learned rho scaled at query time (no retraining)
    N["rho_sens"] = {}
    for f in (0.5, 1.0, 2.0):
        rr = [Run(r.emb, r.rho * f, r.readout) for r in runs["steer"]]
        N["rho_sens"][f"{f:.1f}"] = {f"{w:.1f}": {sp: {kk: e["m"][kk] for kk in ("J", "MAD5", "NDCG") + (("path5", "kNN_AUC") if sp == "cmmd" else ())}
                                                    for sp, e in evaluate(ctx, rr, w=w, splits=("test", "cmmd")).items()}
                                     for w in (0.8, 0.5)}
    # (d) CMMD lesions alone in their breast: BI-RADS and biopsy are given per breast, so here they are the lesion's own
    N["cmmd_single"] = cmmd_single(ctx, runs)
    # (e) training cost: median epoch time (training + validation embedding) over seeds
    N["epoch_sec"] = {}
    for tag in ("S0-FT-B", "S3-STEER", "S9b-KDRAW", "S15-YOTO"):
        meds = []
        for d in seed_dirs(tag):
            with (d / "history.csv").open(encoding="utf-8") as fh:
                meds.append(float(np.median([float(row["sec"]) for row in csv.DictReader(fh)])))
        N["epoch_sec"][tag] = {"median": float(np.median(meds)), "per_seed": meds}
    # trade-off fronts: best seed-mean J among the w-grid points whose MAD@5 is at most m (descriptive, no selection)
    grid = {"val": (0.50, 0.48, 0.46, 0.44), "test": (0.50, 0.48, 0.46, 0.44), "cmmd": (0.70, 0.68, 0.66, 0.65)}
    N["front"] = {k: {sp: {f"{m:.2f}": max([p["J"] for w, p in c[sp].items() if float(w) > 0 and p["MAD5"] <= m], default=None)
                          for m in grid[sp]} for sp in c} for k, c in curves.items()}
    for k in ("ft", "frozen", "supcon"):
        N["front"][k] = {sp: {f"{m:.2f}": (sysres[k][sp]["m"]["J"] if sysres[k][sp]["m"]["MAD5"] <= m else None) for m in grid[sp]}
                         for sp in ("val", "test", "cmmd")}
    for k in ("ft", "frozen", "supcon"):
        N["ndcg_mean"][k] = {sp: float(np.mean([_ndcg_fixed(ctx, runs[k], sp, w) for w in NDCG_WS])) for sp in ("test", "cmmd")}
    N["s_auc"] = {k: s_auc(ctx, runs[k]) for k in ("steer", "axis", "kd") + (("s7", "s13") if have_emb else ())}
    N["s_auc"]["emd_EB"] = s_auc(ctx, runs["emd"])
    N["s_by_birads"] = s_by_birads(ctx, runs["steer"])
    from analyze_steer import probe
    N["probe"] = {k: dict(zip(("z", "labels_only"), probe(single[k]))) for k in ("frozen", "ft", "steer", "kd")}

    # --- paired comparisons ---------------------------------------------------------------------------------------------
    pairs = [("ft_vs_frozen", "frozen", "ft"), ("steer_vs_ft", "ft", "steer"), ("axis_vs_ft", "ft", "axis"),
             ("steer_vs_axis", "axis", "steer"), ("steer_vs_emd", "emd", "steer"), ("steer_vs_supcon", "supcon", "steer"),
             ("kd_vs_steer", "steer", "kd"), ("kd_vs_emd", "emd", "kd")]
    pairs += [(f"steer_vs_{k}", k, "steer") for k in ("graded", "emd03", "emd3", "yoto", "yoto_last") if k in sysres]
    if "yoto" in sysres:
        pairs += [("kd_vs_yoto", "yoto", "kd"), ("yoto_vs_graded", "graded", "yoto")]
    if "yoto_last" in sysres:  # selection check: the last-epoch state instead of the best validation epoch
        pairs += [("kd_vs_yoto_last", "yoto_last", "kd"), ("yotolast_vs_yoto", "yoto", "yoto_last")]
    if have_emb:
        pairs += [("s7_vs_ingr", "s7_ingr", "s7"), ("s13_vs_ingr", "s13_ingr", "s13"), ("s13_vs_s7", "s7", "s13"),
                  ("s13_vs_steer", "steer", "s13"), ("s7final_vs_committee", "committee", "s7_final"),
                  ("s13final_vs_committee", "committee", "s13_final"), ("steerfinal_vs_committee", "committee", "steer_final"),
                  ("s13final_vs_s13", "s13", "s13_final"), ("s7final_vs_s7", "s7", "s7_final"),
                  ("steerfinal_vs_steer", "steer", "steer_final"), ("s13final_vs_ft", "ft", "s13_final")]
    N["paired"] = {name: compare(ctx, sysres[a], sysres[b]) for name, a, b in pairs}
    # every table row against finding-only fine-tuning (significance marks of the comparison table)
    N["vs_ft"] = {k: compare(ctx, sysres["ft"], sysres[k]) for k in sysres if k not in ("ft", "s7_ingr", "s13_ingr")}
    # the component stack of the ablation table, each row against the previous one
    stack = ["ft", "axis", "steer", "kd"] + (["s13", "s13_final"] if have_emb else [])
    N["stack"] = {f"{b}_vs_{a}": compare(ctx, sysres[a], sysres[b]) for a, b in zip(stack, stack[1:])}
    if have_emb:
        N["stack"]["s7_vs_steer"] = compare(ctx, sysres["steer"], sysres["s7"])
    # steering at w = .5 against w = 1 within STEER (does steering cost finding J?)
    st05 = evaluate(ctx, runs["steer"], w=0.5)
    ax05 = evaluate(ctx, runs["axis"], w=0.5)
    N["paired"]["steer_w05_vs_w1"] = compare(ctx, sysres["steer"], st05)
    N["paired"]["axis_w05_vs_w1"] = compare(ctx, sysres["axis"], ax05)
    N["paired"]["steer_w05_vs_axis_w05"] = compare(ctx, ax05, st05)
    kd08 = evaluate(ctx, runs["kd"], w=0.8)
    N["paired"]["kd_w08_vs_w1"] = compare(ctx, sysres["kd"], kd08)
    N["paired"]["kd_w08_vs_emd"] = compare(ctx, sysres["emd"], kd08)
    if "yoto" in runs:  # S15: the loss-conditional baseline steered (w = .5) and at the trade-off of GRADED (w = .7)
        yo05, yo07 = evaluate(ctx, runs["yoto"], w=0.5), evaluate(ctx, runs["yoto"], w=0.7)
        N["paired"]["yoto_w05_vs_w1"] = compare(ctx, sysres["yoto"], yo05)
        N["paired"]["yoto_w07_vs_graded"] = compare(ctx, sysres["graded"], yo07)
        N["paired"]["steer_w05_vs_yoto_w05"] = compare(ctx, yo05, st05)
        N["yoto_w07"] = {sp: yo07[sp]["m"] for sp in yo07}
    if "yoto_last" in runs:
        yl05 = evaluate(ctx, runs["yoto_last"], w=0.5)
        N["paired"]["yotolast_w05_vs_w1"] = compare(ctx, sysres["yoto_last"], yl05)
        N["paired"]["steer_w05_vs_yotolast_w05"] = compare(ctx, yl05, st05)
    if have_emb:
        s13_05 = evaluate(ctx, runs["s13"], w=0.5)
        N["paired"]["s13_w05_vs_w1"] = compare(ctx, sysres["s13"], s13_05)

    # --- CMMD halves for the headline comparisons ---------------------------------------------------------------------
    N["halves"] = {}
    for name, a, b in [p for p in pairs if p[0] in ("steer_vs_ft", "kd_vs_steer", "s7_vs_ingr", "s13final_vs_committee", "s7final_vs_committee")]:
        N["halves"][name] = {}
        for hn, mask in ctx.halves.items():
            ix = np.where(mask)[0]
            hm = [ctx.metas["cmmd"][i] for i in ix]
            pa, pb = _half_ap(ctx, runs, a, hn, ix, hm), _half_ap(ctx, runs, b, hn, ix, hm)
            if pa is None or pb is None:
                continue
            d = paired_j(pa, pb, hm)
            N["halves"][name][hn] = {"dJ": d["dJ"], "dJ_p": d["dJ_p"]}

    # --- ablations (vs STEER, single runs, plain w = 1) ---------------------------------------------------------------
    N["ablations"] = {}
    for tag, desc in ABLATIONS:
        if not seed_dirs(tag):
            continue
        r = evaluate(ctx, runs_of_tag(ctx, tag, tune=False), w=1.0)
        ref = sysres["kd"] if tag.startswith("S9c") else sysres["steer"]
        N["ablations"][tag] = {"desc": desc, "n_runs": r["test"]["m"]["n_runs"], "m": {sp: r[sp]["m"] for sp in r},
                               "ref": "S9b-KDRAW" if tag.startswith("S9c") else "S3-STEER", "paired": compare(ctx, ref, r)}

    # box-refinement head (S5-LOC, box_refine_eval.py per-query AP, seed means): refined crop vs the loose 1.5x query box
    br = torch.load(OUT_ROOT / "S5-LOC" / "box_refine_perquery.pt", weights_only=False)
    yt = ctx.y["test"].numpy() > 0
    N["box_refine"] = {}
    for c in ("exp1.25", "exp1.5"):
        d = paired_j(br[f"{c} query w1.0"], br[f"{c} refined1 w1.0"], ctx.metas["test"])
        N["box_refine"][c] = {"J_query": j_of(br[f"{c} query w1.0"], yt), "J_refined": j_of(br[f"{c} refined1 w1.0"], yt),
                              "J_oracle": j_of(br[f"{c} oracle w1.0"], yt), "dJ": d["dJ"], "dJ_p": d["dJ_p"]}

    # --- data table ------------------------------------------------------------------------------------------------------
    N["data"] = data_counts(ctx)

    out = EXP / "numbers.json"
    out.write_text(json.dumps(N, indent=1, default=_json), encoding="utf-8")
    print("saved", out)
    write_tables(N, have_emb)


def j_of(ap: np.ndarray, y: np.ndarray) -> float:
    """J = (mAP + mean over findings of the class mean AP) / 2 from a per-query AP@10 array."""
    return float(0.5 * (np.nanmean(ap) + np.mean([np.nanmean(ap[y[:, c]]) for c in range(y.shape[1])])))


def _ndcg_fixed(ctx: Ctx, runs: list[Run], sp: str, w: float) -> float:
    """Graded NDCG_w of a model without a suspicion readout: its ranking does not change with w."""
    jac, kb = ctx.rel[sp]
    return float(np.mean([ndcg(r.zs(sp)[0] @ r.zs(sp)[0].T, w * jac + (1 - w) * kb, ctx.elig[sp]) for r in runs]))


def _half_ap(ctx: Ctx, runs: dict, key: str, hn: str, ix: np.ndarray, hm: list) -> np.ndarray | None:
    """Per-query AP on a CMMD half (hn = dev | conf) with the half as gallery (EXP42b convention)."""
    if key == "committee":
        fin = {}
        for fn in ("per_query_a.pt", "per_query_b.pt"):
            if fn == "per_query_a.pt" or (T3 / "exp42b_final_ccp" / fn).exists():
                fin.update(torch.load(T3 / "exp42b_final_ccp" / fn, weights_only=False))
        ap = fin["W3-C+AQE"][f"cmmd_{hn}"]["ap_at_10"]
        assert len(ap) == len(ix)
        return ap
    final = key.endswith("_final")
    base = {"steer_final": "steer_tta", "s7_final": "s7_tta", "s13_final": "s13_tta"}.get(key, key)
    if base not in runs:
        return None
    pers = []
    el = eligibility(hm, hm)
    for r in runs[base]:
        z, s = r.zs("cmmd")
        z, s = z[ix], (s[ix] if s is not None else None)
        if final:
            zv, sv = r.zs("val")
            p = choose_aqe(ctx, zv, sv, r.rho, 1.0)
            sim = expand(z, s, 1.0, r.rho, el, **p)
        else:
            sim = z @ z.T
        pers.append(retrieval_metrics(z, hm, sim=sim)[1]["ap_at_10"])
    return np.nanmean(np.stack(pers), 0)


def align_kl(ctx: Ctx, runs: list[Run], sp: str, w: float, tau: float = 0.1) -> dict[str, float]:
    """Mean over queries of KL(q_w || p_w), q_w = softmax(R_w / tau) and p_w = softmax(sim_w / tau) over the eligible
    gallery (the L_steer objective at evaluation), seed mean; ratio: the same KL divided by that of a constant similarity."""
    jac, kb = ctx.rel[sp]
    ok = ctx.elig[sp]
    r = (w * jac + (1 - w) * kb).double()
    logq = torch.log_softmax((r / tau).masked_fill(~ok, float("-inf")), 1)
    q = logq.exp()
    kl_u = (q * logq.masked_fill(~ok, 0.0)).sum(1) + torch.log(ok.sum(1).double())
    okd = ok.double()
    n = okd.sum(1, keepdim=True)
    rc = (r - (r * okd).sum(1, keepdim=True) / n) * okd
    kls, ratios, corrs = [], [], []
    for run in runs:
        z, s = run.zs(sp, w)
        sim = (z @ z.T if (s is None or w == 1.0) else steer_sim(z, s, w, run.rho)).double()
        logp = torch.log_softmax((sim / tau).masked_fill(~ok, float("-inf")), 1)
        kl = (q * (logq - logp).masked_fill(~ok, 0.0)).sum(1)
        kls.append(kl.mean().item())
        ratios.append((kl.mean() / kl_u.mean()).item())
        # scale-free check of the proposition's condition sim_w = R_w + const: per-query Pearson r over the gallery
        sc = (sim - (sim * okd).sum(1, keepdim=True) / n) * okd
        c = (rc * sc).sum(1) / (rc.pow(2).sum(1) * sc.pow(2).sum(1)).sqrt()
        corrs.append(float(np.nanmean(c.numpy())))
    return {"kl": float(np.mean(kls)), "ratio": float(np.mean(ratios)), "kl_uniform": float(kl_u.mean()),
            "corr": float(np.mean(corrs))}


def sub_ctx(ctx: Ctx, idx: np.ndarray) -> Ctx:
    """The evaluation context with CMMD restricted to the lesions idx (queries and gallery)."""
    c = copy.copy(ctx)
    t = torch.from_numpy(idx)
    jac, kb = ctx.rel["cmmd"]
    c.metas = {**ctx.metas, "cmmd": [ctx.metas["cmmd"][i] for i in idx]}
    c.rel = {**ctx.rel, "cmmd": (jac[t][:, t], kb[t][:, t])}
    c.elig = {**ctx.elig, "cmmd": ctx.elig["cmmd"][t][:, t]}
    c.y = {**ctx.y, "cmmd": ctx.y["cmmd"][t]}
    c.birads = {**ctx.birads, "cmmd": ctx.birads["cmmd"][t]}
    c.mal = ctx.mal[idx]
    return c


def sub_runs(runs: list[Run], sp: str, idx: np.ndarray) -> list[Run]:
    out = []
    for r in runs:
        e = {k: (v[idx] if torch.is_tensor(v) else {w: t[idx] for w, t in v.items()}) for k, v in r.emb[sp].items()}
        out.append(Run({sp: e}, r.rho, r.readout))
    return out


def cmmd_single(ctx: Ctx, runs: dict[str, list[Run]]) -> dict:
    """CMMD lesions that are the only annotated lesion of their breast (any category counted): BI-RADS and biopsy are
    given per breast, so for these lesions they are certainly the lesion's own. Queries and gallery are both restricted
    to the subset; w = 1 unless stated."""
    cnt = Counter((m["patient_id"], m["laterality"]) for m in CMMD().metas)
    idx = np.array([i for i, m in enumerate(ctx.metas["cmmd"]) if cnt[(m["patient_id"], m["laterality"])] == 1])
    sub = sub_ctx(ctx, idx)
    out: dict = {"n": int(len(idx)), "malignant": int(sub.mal.sum()), "patients": len({str(m["patient_id"]) for m in sub.metas["cmmd"]})}
    res = {}
    for k in ("ft", "yoto", "steer", "kd"):
        if k not in runs:
            continue
        rr = sub_runs(runs[k], "cmmd", idx)
        res[k] = evaluate(sub, rr, w=1.0, splits=("cmmd",))
        out[k] = {kk: res[k]["cmmd"]["m"][kk] for kk in ("J", "MAD5", "path5", "kNN_AUC", "NDCG")}
        if k in ("steer", "kd"):
            out[k]["s_auc"] = s_auc(sub, rr)
            e5 = evaluate(sub, rr, w=0.5, splits=("cmmd",))["cmmd"]["m"]
            out[k]["w05"] = {kk: e5[kk] for kk in ("J", "MAD5", "path5", "kNN_AUC")}
    out["paired"] = {name: compare(sub, res[a], res[b])["cmmd"] for name, a, b in
                     (("steer_vs_ft", "ft", "steer"), ("kd_vs_steer", "steer", "kd"), ("steer_vs_yoto", "yoto", "steer"),
                      ("kd_vs_yoto", "yoto", "kd")) if a in res and b in res}
    return out


def top5_change(ctx: Ctx, runs: list[Run], sp: str, w: float) -> float:
    """Mean share of a query's top-5 eligible neighbours at w that are not in its top-5 at w = 1 (mean over runs):
    how much the query-time dial changes what the reader sees."""
    out = []
    for r in runs:
        tops = []
        for ww in (1.0, w):
            z, s = r.zs(sp, ww)
            sim = z @ z.T if (s is None or ww == 1.0) else steer_sim(z, s, ww, r.rho)
            tops.append(sim.masked_fill(~ctx.elig[sp], float("-inf")).topk(5, dim=1).indices)
        same = (tops[1][:, :, None] == tops[0][:, None, :]).any(-1).float().mean(1)
        out.append(1.0 - same.mean().item())
    return float(np.mean(out))


def s_by_birads(ctx: Ctx, runs: list[Run]) -> dict[str, dict]:
    """Seed mean of the standardised suspicion axis per CMMD BI-RADS category (with the malignant share)."""
    S = []
    for r in runs:
        v = r.zs("cmmd")[1].numpy()
        S.append((v - v.mean()) / v.std())
    s = np.mean(S, 0)
    b = ctx.birads["cmmd"].numpy()
    return {str(int(k)): {"n": int((b == k).sum()), "mean_s": float(s[b == k].mean()), "malignant": float(ctx.mal[b == k].mean()),
                          "n_benign": int((~ctx.mal[b == k]).sum()), "auc_within": auc(s[b == k], ctx.mal[b == k])}
            for k in (2, 3, 4, 5)} | {"auc_seedmean_s": auc(s, ctx.mal)}


def data_counts(ctx: Ctx) -> dict[str, dict]:
    out = {}
    for sp in ("train", "val", "test", "cmmd"):
        m = ctx.metas[sp]
        y = label_matrix(m, L3).numpy() > 0
        b = np.array([birads_value(x.get("birads")) for x in m])
        row = {"patients": len({str(x["patient_id"]) for x in m}), "lesions": len(m), "Mass": int(y[:, 0].sum()),
               "Calc": int(y[:, 1].sum()), "AD": int(y[:, 2].sum())}
        for k in (2, 3, 4, 5):
            row[f"B{k}"] = int((b == k).sum())
        if sp == "cmmd":
            row["malignant"] = int(sum(x["pathology"] == "Malignant" for x in m))
        out[sp] = row
    return out


def _json(o: object) -> object:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


LOWER_BETTER = {"MAD5"}


def ranked(values: dict[str, float], key: str) -> dict[str, int]:
    """Rank (1 = best, 2 = second) of each row's value in one column; ties share a rank."""
    v = {k: x for k, x in values.items() if x is not None and np.isfinite(x)}
    order = sorted(set(round(x, 3) for x in v.values()), reverse=key not in LOWER_BETTER)
    return {k: (order.index(round(x, 3)) + 1) for k, x in v.items()}


def mark(text: str, rank: int | None) -> str:
    return f"\\textbf{{{text}}}" if rank == 1 else (f"\\underline{{{text}}}" if rank == 2 else text)


def write_compare_tables(N: dict) -> None:
    """Table 1 (comparison with baselines) and Table 2 (component ablation), MICCAI conventions: arrows in the header,
    best bold and second best underlined per column, mean (SD of J below) over seeds, significance marks against FT."""
    T = PAPER / "tables"
    S, V = N["systems"], N.get("vs_ft", {})
    cols = [("test", "J"), ("test", "mAP"), ("test", "macro"), ("test", "MAD5"),
            ("cmmd", "J"), ("cmmd", "mAP"), ("cmmd", "macro"), ("cmmd", "MAD5"), ("cmmd", "path5"), ("cmmd", "kNN_AUC")]
    rows = [("frozen", "Frozen DINOv2-B"), ("ft", "FT (findings)"),
            ("supcon", "FT + SupCon~\\cite{khosla2020supcon}"), ("graded", "FT + graded~\\cite{dufumier2021yaware}"),
            ("yoto", "FT + YOTO~\\cite{dosovitskiy2020yoto}"),
            ("emd", "FT + BI-RADS head~\\cite{hou2016emd}"), ("committee", "Committee (9 enc.)"),
            ("steer", "STEER (ours)"), ("s13_final", "STEER-full (ours)")]
    rows = [(k, lab) for k, lab in rows if k in S]
    ranks = {c: ranked({k: S[k][c[0]].get(c[1]) for k, _ in rows}, c[1]) for c in cols}

    def cell(k: str, c: tuple[str, str]) -> str:
        x = S[k][c[0]].get(c[1])
        if x is None or not np.isfinite(x):
            return "--"
        t = mark(f"{x:.3f}", ranks[c].get(k))
        if c[1] == "J":
            p = V.get(k, {}).get(c[0], {})
            if p and p.get("dJ_p", 1) < 0.05:
                t += "$^\\dagger$" if p["dJ"] > 0 else "$^\\ddagger$"
            sd = S[k][c[0]].get("J_sd")
            if S[k][c[0]].get("n_runs", 1) > 1 and sd is not None and np.isfinite(sd):
                t = f"\\ms{{{t}}}{{{sd:.3f}}}"
        return t

    out = []
    for i, (k, lab) in enumerate(rows):
        if k == "steer":
            out.append("\\midrule")
        out.append(f"{lab} & " + " & ".join(cell(k, c) for c in cols) + " \\\\")
    (T / "tab_compare_rows.tex").write_text("\n".join(out) + "\n", encoding="utf-8")

    # Table 2: component stack
    yes, no = "\\checkmark", ""
    stack = [("ft", (0, 0, 0, 0, 0)), ("axis", (1, 0, 0, 0, 0)), ("steer", (1, 1, 0, 0, 0)), ("kd", (1, 1, 1, 0, 0)),
             ("s7", (1, 1, 0, 1, 0)), ("s13", (1, 1, 1, 1, 0)), ("s13_final", (1, 1, 1, 1, 1))]
    stack = [(k, f) for k, f in stack if k in S]
    scols = [("test", "J"), ("cmmd", "J"), ("cmmd", "MAD5"), ("cmmd", "path5"), ("cmmd", "kNN_AUC")]
    sranks = {c: ranked({k: S[k][c[0]].get(c[1]) for k, _ in stack}, c[1]) for c in scols}
    out = []
    for k, flags in stack:
        cells = [yes if f else no for f in flags]
        for c in scols:
            x = S[k][c[0]].get(c[1])
            cells.append(mark(f"{x:.3f}", sranks[c].get(k)) if x is not None and np.isfinite(x) else "--")
        out.append(" & ".join(cells) + " \\\\")
    (T / "tab_stack_rows.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_tables(N: dict, have_emb: bool) -> None:
    T = PAPER / "tables"
    S = N["systems"]
    write_compare_tables(N)

    def main_row(name: str, k: str, mark: str = "") -> str:
        t, c = S[k]["test"], S[k]["cmmd"]
        return (f"{name}{mark} & {fj(t)} & {f3(t['mAP'])} & {f3(t['macro'])} & {f3(t.get('MAD5'))} & "
                f"{fj(c)} & {f3(c['mAP'])} & {f3(c['macro'])} & {f3(c.get('MAD5'))} & {f3(c.get('path5'))} & {f3(c.get('kNN_AUC'))} \\\\")

    rows = ["\\multicolumn{11}{l}{\\emph{One training run, plain embedding (mean of three seeds)}} \\\\",
            main_row("Frozen DINOv2-B", "frozen"),
            main_row("FT (findings)", "ft"),
            main_row("FT + SupCon", "supcon"),
            main_row("FT + BI-RADS head", "emd"),
            main_row("FT + axis $s$", "axis"),
            main_row("STEER", "steer"),
            main_row("STEER + KD", "kd")]
    if have_emb:
        rows += ["\\midrule", "\\multicolumn{11}{l}{\\emph{One merged model (weight-space soup of five runs)}} \\\\",
                 main_row("STEER soup", "s7"), main_row("STEER + KD soup", "s13"),
                 "\\midrule", "\\multicolumn{11}{l}{\\emph{+ mirror averaging + steerable $\\alpha$QE}} \\\\",
                 main_row("STEER", "steer_final"), main_row("STEER soup", "s7_final"),
                 main_row("STEER + KD soup", "s13_final", "$^\\ast$")]
    c = S["committee"]
    rows += ["\\midrule", f"Committee (9 enc.) & {f3(c['test']['J'])} & {f3(c['test']['mAP'])} & "
             f"{f3(c['test']['macro'])} & -- & {f3(c['cmmd']['J'])} & {f3(c['cmmd']['mAP'])} & {f3(c['cmmd']['macro'])} & -- & -- & -- \\\\"]
    (T / "tab_main_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # appendix: the full metric list of AGENTS.md for the main systems
    full = [("FT", "ft"), ("STEER", "steer"), ("STEER + KD", "kd")]
    if have_emb:
        full += [("STEER + KD soup$^\\ast$", "s13_final")]
    full += [("Committee", "committee")]
    frow = []
    for sp, name in (("test", "VinDr-Mammo test"), ("cmmd", "CMMD")):
        frow.append(f"\\multicolumn{{15}}{{l}}{{\\emph{{{name}}}}} \\\\")
        for lab_, k in full:
            m = S[k][sp]
            frow.append(f"{lab_} & " + " & ".join(f3(m.get(x)) for x in ("R1", "R5", "R10", "P5", "P10", "mP5", "mAP", "macro", "Mass",
                                                                            "Calc", "AD", "Bt1", "Bp5", "MAD5")) + " \\\\")
    (T / "tab_full_rows.tex").write_text("\n".join(frow) + "\n", encoding="utf-8")

    P = N["paired"]
    lab = {"ft_vs_frozen": "FT vs frozen", "steer_vs_ft": "STEER vs FT", "axis_vs_ft": "FT + $s$ vs FT",
           "steer_vs_axis": "STEER vs FT + $s$", "steer_vs_emd": "STEER vs BI-RADS head", "kd_vs_steer": "KD vs STEER",
           "s7_vs_ingr": "STEER soup vs its runs", "s13_vs_ingr": "KD soup vs its runs", "s13_vs_s7": "KD soup vs STEER soup",
           "s13final_vs_committee": "Final$^\\ast$ vs committee", "s7final_vs_committee": "STEER soup (final) vs committee",
           "steer_vs_yoto": "STEER vs YOTO", "steer_vs_yoto_last": "STEER vs YOTO (last)"}
    prow = []
    for k in ("ft_vs_frozen", "steer_vs_ft", "axis_vs_ft", "steer_vs_axis", "steer_vs_emd", "steer_vs_yoto", "steer_vs_yoto_last", "kd_vs_steer", "s7_vs_ingr",
              "s13_vs_s7", "s13final_vs_committee"):
        if k not in P:
            continue
        t, c = P[k]["test"], P[k]["cmmd"]
        prow.append(f"{lab[k]} & {fd(t['dJ'])} & {fp(t['dJ_p'])} & {fd(c['dJ'])} & {fp(c['dJ_p'])} & "
                    f"{fd(c.get('dMAD5'))} & {fp(c.get('dMAD5_p'))} & {fd(c.get('dkNN_AUC'))} & {fp(c.get('dkNN_AUC_p'))} \\\\")
    (T / "tab_paired_rows.tex").write_text("\n".join(prow) + "\n", encoding="utf-8")

    arow = []
    for tag, a in N["ablations"].items():
        t, c = a["paired"]["test"], a["paired"]["cmmd"]
        ref = "KD" if a["ref"] == "S9b-KDRAW" else "STEER"
        runs_note = "" if a["n_runs"] == 3 else f" ({a['n_runs']} seed{'s' if a['n_runs'] != 1 else ''})"
        arow.append(f"{dict(ABLATIONS).get(tag, a['desc'])}{runs_note} & {ref} &{f3(a['m']['test']['J'])} & {fd(t['dJ'])} & {fp(t['dJ_p'])} & {f3(a['m']['cmmd']['J'])} & "
                    f"{fd(c['dJ'])} & {fp(c['dJ_p'])} & {fd(c.get('dMAD5'))} \\\\")
    (T / "tab_ablation_rows.tex").write_text("\n".join(arow) + "\n", encoding="utf-8")

    write_diag_tables(N)

    D = N["data"]
    name = {"train": "VinDr-Mammo train", "val": "VinDr-Mammo val", "test": "VinDr-Mammo test", "cmmd": "CMMD (external)"}
    drow = []
    for sp in ("train", "val", "test", "cmmd"):
        r = D[sp]
        b = " / ".join(str(r[f"B{k}"]) for k in (2, 3, 4, 5))
        drow.append(f"{name[sp]} & {r['patients']:,} & {r['lesions']:,} & {r['Mass']:,} & {r['Calc']:,} & {r['AD']} & {b} & "
                    f"{r['malignant'] if 'malignant' in r else 'n/a'} \\\\".replace(",", "{,}"))
    (T / "tab_data_rows.tex").write_text("\n".join(drow) + "\n", encoding="utf-8")
    print("tables written to", T)


def write_diag_tables(N: dict) -> None:
    """Supplementary diagnostics: target alignment and graded NDCG along w; the CMMD single-lesion-breast subset; the
    bandwidth sensitivity of the dial."""
    T = PAPER / "tables"
    if "align" not in N:
        return
    names = [("ft", "FT (findings)"), ("graded", "FT + graded"), ("yoto", "FT + YOTO"), ("emd", "FT + BI-RADS head$^\\S$"),
             ("axis", "FT + axis $s$$^\\S$"), ("steer", "STEER"), ("kd", "STEER + KD")]
    names = [(k, lab) for k, lab in names if k in N["align"]]
    cols = [(sp, w) for sp in ("test", "cmmd") for w in ("1.0", "0.5", "0.2")]
    rows = ["\\multicolumn{7}{l}{\\emph{Per-query Pearson $r$ of $\\mathrm{sim}_w$ with $R_w$ ($\\uparrow$)}} \\\\"]
    for block, get, low in (("align", lambda k, sp, w: N["align"][k][sp][w]["corr"], False),
                            ("ndcg", lambda k, sp, w: N["ndcg_w"][k][sp][w], False)):
        if block == "ndcg":
            rows += ["\\midrule", "\\multicolumn{7}{l}{\\emph{Graded NDCG@10 with relevance $R_w$ ($\\uparrow$)}} \\\\"]
        best = {c: (min if low else max)(get(k, *c) for k, _ in names) for c in cols}
        for k, lab in names:
            cells = []
            for c in cols:
                x = get(k, *c)
                cells.append(f"\\textbf{{{x:.3f}}}" if round(x, 3) == round(best[c], 3) else f"{x:.3f}")
            rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    (T / "tab_diag_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    C = N["cmmd_single"]
    rob = [f"\\multicolumn{{6}}{{l}}{{\\emph{{CMMD lesions alone in their breast ({C['n']:,} lesions, {C['malignant']:,} malignant), $w=1$}}}} \\\\".replace(",", "{,}")]
    for k, lab in (("ft", "FT (findings)"), ("yoto", "FT + YOTO"), ("steer", "STEER"), ("kd", "STEER + KD")):
        if k in C:
            m = C[k]
            sa = f"{m['s_auc']['auc']:.3f}" if "s_auc" in m else "n/a"
            rob.append(f"{lab} & {m['J']:.3f} & {m['MAD5']:.3f} & {m['path5']:.3f} & {m['kNN_AUC']:.3f} & {sa} \\\\")
    (T / "tab_single_rows.tex").write_text("\n".join(rob) + "\n", encoding="utf-8")

    R = N["rho_sens"]
    rs = []
    for f in ("0.5", "1.0", "2.0"):
        cells = []
        for w in ("0.8", "0.5"):
            t, c = R[f][w]["test"], R[f][w]["cmmd"]
            cells += [f"{t['J']:.3f}", f"{t['MAD5']:.3f}", f"{c['J']:.3f}", f"{c['MAD5']:.3f}"]
        rs.append(f"$\\rho\\times{float(f):g}$ & " + " & ".join(cells) + " \\\\")
    (T / "tab_rho_rows.tex").write_text("\n".join(rs) + "\n", encoding="utf-8")


def cmd_rewrite() -> None:
    """Re-write the LaTeX rows from numbers.json (formatting changes only; no recomputation)."""
    N = json.loads((EXP / "numbers.json").read_text(encoding="utf-8"))
    write_tables(N, "s13_final" in N["systems"])


if __name__ == "__main__":
    {"embed": cmd_embed, "tables": cmd_tables, "rewrite": cmd_rewrite}[sys.argv[1]]()
