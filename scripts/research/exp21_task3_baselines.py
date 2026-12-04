"""EXP21: baselines of the three-finding retrieval task (Mass, Calc, AD) on CV, VinDr test and CMMD.

Systems (heads re-trained with three targets; backbones unchanged):
  RAW          mean cosine of the nine frozen backbones' tight-ROI features (no training)
  FT-ROI/ORTHO fine-tuned DINOv2-S encoders (seeds 42/123/2026; fine-tuned earlier on the four-finding train
               split) with a ROI-only or ROI+own-view-global orthogonal head
  COMM-ROI/ORTHO nine frozen backbones x 3 heads, mean cosine
Screening: 5-fold patient-level CV on the train split (1 replicate). Hold-out: 3 replicates (committee) or
3 encoders x 3 heads (FT) trained on the full train split; VinDr test (358 queries) and CMMD (1,702 queries).
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent))
from exp10_final_system import FROZEN, feats_all  # noqa: E402
from rcache import CACHE  # noqa: E402
from external_cmmd import CMMD, OUT as CMMD_DIR  # noqa: E402
from featlib import evaluate_sim, write_json, write_rows  # noqa: E402
from heads import embed, train_head  # noqa: E402
from task3 import L3, N_FOLDS, OUT_ROOT, Task3, cv_evaluate, summarize, targets  # noqa: E402

OUT = OUT_ROOT / "exp21_baselines"


class Features:
    """Frozen / fine-tuned features for VinDr records and CMMD three-finding lesions."""

    def __init__(self, task: Task3) -> None:
        self.task = task
        # ft42/ft123/ft2026: lesion embeddings of an earlier fine-tuned model (emb_lesion4_seed*), loaded only if
        # present; the committee and STEER use the frozen encoders alone.
        self.vin = {b: feats_all(b) for b in FROZEN}
        for s in (42, 123, 2026):
            if (CACHE / f"emb_lesion4_seed{s}").exists():
                self.vin[f"ft{s}"] = feats_all(f"ft{s}")
        cm = CMMD()
        keep = [i for i, m in enumerate(cm.metas) if m["finding_categories"] in L3]
        self.cmmd_metas = [cm.metas[i] for i in keep]
        self.cmmd = {}
        for b in FROZEN:
            self.cmmd[b] = {a: cm.frozen(b, a)[keep] for a in ("tight_224", "global_224")}
        for s in (42, 123, 2026):
            if not (CMMD_DIR / f"emb_lesion4_seed{s}").exists():
                continue
            d = {}
            for a in ("tight_224", "global_224"):
                x = F.normalize(torch.load(CMMD_DIR / f"emb_lesion4_seed{s}" / f"{a}.pt", weights_only=False)["embeddings"].float(), dim=-1)
                x = x[cm.global_index] if a == "global_224" else x[cm.box_index]
                d[a] = x[keep]
            self.cmmd[f"ft{s}"] = d

    def vindr(self, b: str, rec_idx: list[int] | np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.vin[b]
        return f["tight_224"][rec_idx], f["global_224"][rec_idx]


def fit(fe: Features, b: str, variant: str, seed: int, train_pos: np.ndarray, dev: torch.device):
    """Train one head on the train-split positions `train_pos`; early stopping on the official val split."""
    t = fe.task
    rec = [t.idx["train"][i] for i in train_pos]
    tl, ta = fe.vindr(b, rec)
    y = targets([t.metas["train"][i] for i in train_pos])
    vl, va = fe.vindr(b, t.idx["val"])
    out = train_head(variant, (tl, ta, y), (vl, va, t.metas["val"]), None, seed=seed, data_seed=42 + seed % 97)
    return out.head.to(dev)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    task = Task3()
    fe = Features(task)
    ntr = len(task.metas["train"])
    systems = {
        "FT-ROI": ("local", [(enc, 100 * hs + int(enc[2:]) % 7) for enc in ("ft42", "ft123", "ft2026") for hs in range(3)], "ft"),
        "FT-ORTHO": ("orthogonal", [(enc, 100 * hs + int(enc[2:]) % 7) for enc in ("ft42", "ft123", "ft2026") for hs in range(3)], "ft"),
        "COMM-ROI": ("local", [(b, 5000 + 10 * hs + FROZEN.index(b)) for b in FROZEN for hs in range(3)], "comm"),
        "COMM-ORTHO": ("orthogonal", [(b, 5000 + 10 * hs + FROZEN.index(b)) for b in FROZEN for hs in range(3)], "comm"),
    }
    rows, store = [], {}
    # ---------------- RAW reference (no training) ----------------
    def raw_sim(rec_idx):
        return torch.stack([fe.vindr(b, rec_idx)[0] @ fe.vindr(b, rec_idx)[0].T for b in FROZEN]).mean(0)
    cv_raw = cv_evaluate(task, lambda k, held: raw_sim([task.idx["train"][i] for i in held]))
    te = evaluate_sim(raw_sim(task.idx["test"]), task.metas["test"]).per_query
    cm_sim = torch.stack([fe.cmmd[b]["tight_224"] @ fe.cmmd[b]["tight_224"].T for b in FROZEN]).mean(0)
    cmq = evaluate_sim(cm_sim, fe.cmmd_metas).per_query
    store["RAW"] = {"cv": cv_raw, "test": te, "cmmd": cmq}
    rows.append({"system": "RAW", "run": 0, **{f"cv_{k}": v for k, v in summarize(cv_raw, task.metas["train"]).items()},
                 **{f"test_{k}": v for k, v in summarize(te, task.metas["test"]).items()},
                 **{f"cmmd_{k}": v for k, v in summarize(cmq, fe.cmmd_metas).items()}})
    print("RAW", {k: round(v, 4) for k, v in rows[-1].items() if k.endswith("map_at_10")}, flush=True)
    # ---------------- trained systems ----------------
    for name, (variant, members, kind) in systems.items():
        # CV screening: FT uses one head per encoder (hs=0); committee one replicate (27 heads)
        cv_members = [m for m in members if kind == "comm" or m[1] < 100]
        def fold_sim(k, held, cv_members=cv_members, variant=variant):
            train_pos = np.where(task.folds != k)[0]
            rec_held = [task.idx["train"][i] for i in held]
            sims = []
            for b, seed in cv_members:
                h = fit(fe, b, variant, seed + 1000 * (k + 1), train_pos, dev)
                z = embed(h, *fe.vindr(b, rec_held), dev)[1]
                sims.append(z @ z.T)
            return torch.stack(sims).mean(0)
        cv = cv_evaluate(task, fold_sim)
        # hold-out runs
        runs = [[m] for m in members] if kind == "ft" else [[(b, s + 100 * rep) for b, s in members] for rep in range(3)]
        te_list, cm_list = [], []
        for ri, run in enumerate(runs):
            st, sc = [], []
            for b, seed in run:
                h = fit(fe, b, variant, seed, np.arange(ntr), dev)
                zt = embed(h, *fe.vindr(b, task.idx["test"]), dev)[1]
                zc = embed(h, fe.cmmd[b]["tight_224"], fe.cmmd[b]["global_224"], dev)[1]
                st.append(zt @ zt.T); sc.append(zc @ zc.T)
            rt = evaluate_sim(torch.stack(st).mean(0), task.metas["test"]).per_query
            rc = evaluate_sim(torch.stack(sc).mean(0), fe.cmmd_metas).per_query
            te_list.append(rt); cm_list.append(rc)
            rows.append({"system": name, "run": ri, **({f"cv_{k}": v for k, v in summarize(cv, task.metas["train"]).items()} if ri == 0 else {}),
                         **{f"test_{k}": v for k, v in summarize(rt, task.metas["test"]).items()},
                         **{f"cmmd_{k}": v for k, v in summarize(rc, fe.cmmd_metas).items()}})
            print(name, ri, {k: round(v, 4) for k, v in rows[-1].items() if k.endswith(("map_at_10", "ap_Architectural Distortion"))}, flush=True)
        avg = lambda lst: {k: np.nanmean(np.stack([q[k] for q in lst]), 0) for k in lst[0]}  # noqa: E731
        store[name] = {"cv": cv, "test": avg(te_list), "cmmd": avg(cm_list)}
    torch.save(store, OUT / "per_query.pt")
    write_rows(OUT / "runs.csv", rows)
    agg = defaultdict(list)
    for r in rows:
        agg[r["system"]].append(r)
    summary = []
    for s, rs in agg.items():
        e = {"system": s, "runs": len(rs)}
        for k in rs[0]:
            if k in ("system", "run"):
                continue
            v = np.array([x.get(k, np.nan) for x in rs], dtype=float)
            e[k] = f"{np.nanmean(v):.4f} +/- {np.nanstd(v, ddof=1) if np.isfinite(v).sum() > 1 else 0:.4f}"
        summary.append(e)
    write_rows(OUT / "summary.csv", summary)
    write_json(OUT / "config.json", {"folds": N_FOLDS, "labels": L3, "cv_replicates": 1, "holdout_replicates": 3})


if __name__ == "__main__":
    main()
