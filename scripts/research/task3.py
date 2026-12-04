"""Three-finding retrieval task (Mass, Suspicious Calcification, Architectural Distortion).

Focal asymmetry is defined against the contralateral breast and is left to a later bilateral stage.
Rules: boxes whose only in-scope label is Focal Asymmetry are removed from queries and galleries; boxes that
carry Focal Asymmetry together with another finding keep the other finding(s).

Protocol
  screening : 5-fold patient-level cross-validation on the official TRAIN split (early stopping on the
              official validation split; each held-out fold is its own retrieval gallery)
  hold-out  : official VinDr test split and CMMD (TOMPEI-CMMD MLO polygons), used only for the baseline,
              for methods that pass screening, and for the final system
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from featlib import (RESEARCH_ROOT, cluster_bootstrap_delta, evaluate_sim, label_matrix, macro_bootstrap_delta,  # noqa: E402
                     write_rows)
from rcache import CACHE, load_records  # noqa: E402

L3 = ["Mass", "Suspicious Calcification", "Architectural Distortion"]
OUT_ROOT = RESEARCH_ROOT / "task3"
FOLDS_CSV = OUT_ROOT / "cv_folds_train.csv"
N_FOLDS = 5


def _l3(meta: dict[str, object]) -> list[str]:
    return [x for x in str(meta.get("finding_categories", "")).split("|") if x in L3]


def targets(metas: list[dict[str, object]]) -> torch.Tensor:
    return label_matrix(metas, L3)


class Task3:
    """VinDr lesion records of the three-finding task, indexed into the research cache."""

    def __init__(self) -> None:
        recs = load_records()
        self.records = recs
        self.idx: dict[str, list[int]] = {}
        self.metas: dict[str, list[dict[str, object]]] = {}
        for split in ("train", "val", "test"):
            ids, metas = [], []
            for i, r in enumerate(recs):
                if r["split"] != split or r["kind"] != "lesion":
                    continue
                labs = _l3(r)
                if not labs:
                    continue
                ids.append(i)
                metas.append(dict(r, finding_categories="|".join(labs)))
            self.idx[split], self.metas[split] = ids, metas
        self.folds = self._folds()

    def _folds(self) -> np.ndarray:
        metas = self.metas["train"]
        if FOLDS_CSV.exists():
            rows = {r["bbox_id"]: int(r["fold"]) for r in csv.DictReader(FOLDS_CSV.open(encoding="utf-8"))}
            return np.array([rows[str(m["bbox_id"])] for m in metas])
        # patient-level folds, balanced for the rare finding (AD) and for calcification
        by_patient: dict[str, list[int]] = defaultdict(list)
        for i, m in enumerate(metas):
            by_patient[str(m["patient_id"])].append(i)
        rng = np.random.default_rng(2026)
        patients = list(by_patient)
        rng.shuffle(patients)

        def key(p: str) -> tuple[int, int, int]:
            labs = {l for i in by_patient[p] for l in _l3(metas[i])}
            return ("Architectural Distortion" in labs, "Suspicious Calcification" in labs, len(by_patient[p]))

        patients.sort(key=key, reverse=True)
        load = np.zeros(N_FOLDS)
        ad_load = np.zeros(N_FOLDS)
        fold_of: dict[str, int] = {}
        for p in patients:
            has_ad = key(p)[0]
            order = np.lexsort((load, ad_load)) if has_ad else np.argsort(load, kind="stable")
            f = int(order[0])
            fold_of[p] = f
            load[f] += len(by_patient[p])
            ad_load[f] += has_ad
        folds = np.array([fold_of[str(m["patient_id"])] for m in metas])
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        write_rows(FOLDS_CSV, [{"bbox_id": m["bbox_id"], "patient_id": m["patient_id"], "fold": int(f)} for m, f in zip(metas, folds)])
        return folds


# ------------------------------------------------------------------------------------------------
# evaluation helpers
# ------------------------------------------------------------------------------------------------


def summarize(per_query: dict[str, np.ndarray], metas: list[dict[str, object]]) -> dict[str, float]:
    """mAP@10, macro mAP@10 (three findings), R@1, P@5 and per-finding AP from per-query arrays."""
    y = label_matrix(metas, L3).numpy() > 0
    ap = per_query["ap_at_10"]
    out = {"n_queries": float(np.isfinite(ap).sum()), "map_at_10": float(np.nanmean(ap)),
           "recall_at_1": float(np.nanmean(per_query["recall_at_1"])), "precision_at_5": float(np.nanmean(per_query["precision_at_5"]))}
    cls = []
    for c, lab in enumerate(L3):
        v = float(np.nanmean(ap[y[:, c]]))
        out[f"ap_{lab}"] = v
        cls.append(v)
    out["macro_map_at_10"] = float(np.mean(cls))
    out["J"] = 0.5 * out["map_at_10"] + 0.5 * out["macro_map_at_10"]
    return out


def cv_evaluate(task: Task3, fold_sim: Callable[[int, np.ndarray], torch.Tensor]) -> dict[str, np.ndarray]:
    """fold_sim(k, held_out_idx) -> similarity matrix among the held-out train boxes of fold k.

    Returns per-query arrays over the whole train split (each box is a query exactly once).
    """
    metas = task.metas["train"]
    n = len(metas)
    keys = ("ap_at_10", "recall_at_1", "precision_at_5")
    out = {k: np.full(n, np.nan) for k in keys}
    for k in range(N_FOLDS):
        held = np.where(task.folds == k)[0]
        sim = fold_sim(k, held)
        r = evaluate_sim(sim, [metas[i] for i in held])
        for key in keys:
            out[key][held] = r.per_query[key]
    return out


def paired(a: np.ndarray, b: np.ndarray, metas: list[dict[str, object]], iters: int = 10000) -> dict[str, float]:
    """Patient-cluster paired bootstrap of b - a for mAP and three-finding macro mAP."""
    pats = [str(m["patient_id"]) for m in metas]
    d = cluster_bootstrap_delta(a, b, pats, iters=iters)
    y = label_matrix(metas, L3).numpy() > 0
    # macro over the three findings (macro_bootstrap_delta uses the metas' labels, FA absent)
    dm = macro_bootstrap_delta(a, b, metas, iters=min(iters, 3000))
    return {"d_map": d["delta"], "map_ci": (d["ci_low"], d["ci_high"]), "p_map": d["p"],
            "d_macro": dm["delta"], "macro_ci": (dm["ci_low"], dm["ci_high"]), "p_macro": dm["p"],
            "d_ad": float(np.nanmean(b[y[:, 2]]) - np.nanmean(a[y[:, 2]]))}


def counterparts(task: "Task3", max_mm: float = 30.0, require_shared: bool = True) -> dict[str, np.ndarray]:
    """Ipsilateral CC<->MLO counterpart of every task lesion (index within the same split, -1 if none).

    Candidates: same study, same laterality, the other view, at least one shared finding. When several
    candidates exist, a one-to-one assignment (Hungarian) minimises the difference in distance from the chest
    wall (mm, along the image x-axis; the landmark `lm_chest_left` gives the chest-wall side). Pairs whose
    depth difference exceeds `max_mm` are left unmatched. With require_shared=False the finding labels are
    ignored (geometry-only matching, as available at inference).
    """
    from scipy.optimize import linear_sum_assignment

    spacing = {}
    try:
        from featlib import META_CSV
        with META_CSV.open(encoding="utf-8") as f:
            rd = csv.reader(f)
            h = next(rd)
            j = h.index("Imager Pixel Spacing")
            for row in rd:
                try:
                    spacing[row[0]] = float(row[j].strip("[]").split(",")[0])
                except ValueError:
                    pass
    except (OSError, ValueError):
        pass

    def depth_mm(m: dict[str, object]) -> float:
        xc = 0.5 * (float(m["x_min"]) + float(m["x_max"]))
        w = float(m["image_w"])
        d = xc if float(m.get("lm_chest_left", 1) or 1) > 0.5 else w - xc
        return d * spacing.get(str(m["image_id"]), 0.085)

    out = {}
    for split in ("train", "val", "test"):
        metas = task.metas[split]
        cp = np.full(len(metas), -1)
        groups: dict[tuple[str, str], list[int]] = defaultdict(list)
        for i, m in enumerate(metas):
            groups[(str(m["study_id"]), str(m["laterality"]))].append(i)
        for idxs in groups.values():
            cc = [i for i in idxs if metas[i]["view"] == "CC"]
            mlo = [i for i in idxs if metas[i]["view"] == "MLO"]
            if not cc or not mlo:
                continue
            cost = np.full((len(cc), len(mlo)), 1e6)
            for a, i in enumerate(cc):
                for b, j in enumerate(mlo):
                    if not require_shared or set(_l3(metas[i])) & set(_l3(metas[j])):
                        cost[a, b] = abs(depth_mm(metas[i]) - depth_mm(metas[j]))
            ra, cb = linear_sum_assignment(cost)
            for a, b in zip(ra, cb):
                if cost[a, b] <= max_mm:
                    cp[cc[a]], cp[mlo[b]] = mlo[b], cc[a]
        out[split] = cp
    return out


def paired_j(a: np.ndarray, b: np.ndarray, metas: list[dict[str, object]], iters: int = 5000, seed: int = 2026) -> dict[str, float]:
    """Patient-cluster paired bootstrap of J = 0.5*(mAP + macro mAP) and its parts for system b vs a.

    a, b: per-query AP@10 over the same queries. Returns deltas, 95% CIs and two-sided p for dJ, dmAP, dmacro.
    """
    y = label_matrix(metas, L3).numpy() > 0
    pats = np.array([str(m["patient_id"]) for m in metas])
    uniq, inv = np.unique(pats, return_inverse=True)
    ok = np.isfinite(a) & np.isfinite(b)
    P = len(uniq)

    def sums(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s_all = np.bincount(inv[ok], weights=v[ok], minlength=P)
        s_cls = np.stack([np.bincount(inv[ok & y[:, c]], weights=v[ok & y[:, c]], minlength=P) for c in range(len(L3))])
        return s_all, s_cls

    n_all = np.bincount(inv[ok], minlength=P).astype(float)
    n_cls = np.stack([np.bincount(inv[ok & y[:, c]], minlength=P) for c in range(len(L3))]).astype(float)
    sa_all, sa_cls = sums(a)
    sb_all, sb_cls = sums(b)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, P, size=(iters, P))

    def stats(s_all, s_cls, idx):
        m = s_all[idx].sum(-1) / n_all[idx].sum(-1)
        macro = np.mean(s_cls[:, idx].sum(-1) / np.maximum(n_cls[:, idx].sum(-1), 1), axis=0)
        return m, macro

    ma, mca = stats(sa_all, sa_cls, draws)
    mb, mcb = stats(sb_all, sb_cls, draws)
    full = np.arange(P)
    fa, fca = stats(sa_all, sa_cls, full)
    fb, fcb = stats(sb_all, sb_cls, full)
    out = {}
    for name, d_boot, d_full in (("dJ", 0.5 * (mb - ma) + 0.5 * (mcb - mca), 0.5 * (fb - fa) + 0.5 * (fcb - fca)),
                                 ("dmAP", mb - ma, fb - fa), ("dmacro", mcb - mca, fcb - fca)):
        lo, hi = np.percentile(d_boot, [2.5, 97.5])
        p = 2 * min((d_boot <= 0).mean(), (d_boot >= 0).mean())
        out[name] = float(d_full)
        out[f"{name}_ci"] = (float(lo), float(hi))
        out[f"{name}_p"] = float(max(p, 1 / iters))
    for c, lab in enumerate(L3):
        out[f"d_ap_{lab}"] = float(np.nanmean(b[ok & y[:, c]]) - np.nanmean(a[ok & y[:, c]]))
    return out


if __name__ == "__main__":
    t = Task3()
    for s in ("train", "val", "test"):
        y = targets(t.metas[s]).sum(0).tolist()
        print(s, len(t.metas[s]), dict(zip(L3, y)))
    for k in range(N_FOLDS):
        held = np.where(t.folds == k)[0]
        y = targets([t.metas["train"][i] for i in held]).sum(0).tolist()
        print(f"fold {k}: boxes {len(held)}, patients {len({t.metas['train'][i]['patient_id'] for i in held})}, {dict(zip(L3, y))}")
