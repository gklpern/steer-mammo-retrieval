"""Robustness checks for the MIDL 2027 draft (paper/midl2027/steer), CPU only, from stored embeddings.

  python paper_midl_robustness.py

(1) Mirrored CMMD boxes: six used lesions in four MLO images have boxes on the empty side of the image (their tight
    crops are black; TOMPEI-CMMD raw-data audit, 2026-10-04). Every CMMD metric is recomputed with these six lesions
    removed from queries and gallery, and compared with the full-set value.
(2) CMMD split halves: the pre-registered patient-level dev / conf halves (cmmd_split.py). Each half is its own gallery
    (EXP42b convention). Headline systems and paired comparisons are reported per half, including the clinical metrics.
(3) Box robustness (VinDr test): parsed from logs/box_robustness_stage0-3.log (box_robustness.py, EXP44 protocol).

Output: results/research_2026_09/single/paper_v4/robustness_midl.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
import paper_v4_export as X  # noqa: E402
from ftlib import OUT_ROOT  # noqa: E402

MIRRORED = {f"cmmd:poly_{n}" for n in ("00551", "01193", "01194", "01199", "01200", "01669")}
OUT = OUT_ROOT / "paper_v4" / "robustness_midl.json"
KEYS = ("J", "mAP", "macro", "MAD5", "path5", "kNN_AUC")


def load_runs(ctx: X.Ctx) -> dict[str, list[X.Run]]:
    runs = {k: X.runs_of_tag(ctx, t) for k, t in
            {"ft": "S0-FT-B", "steer": "S3-STEER", "kd": "S9b-KDRAW", "yoto": "S15-YOTO"}.items()}
    runs["s7_ingr"] = X.runs_from_dirs(X.SOUPS["S7"])
    emb = X.EXP / "emb"
    runs["s7"] = X.runs_from_emb(emb / "soup_S7.pt", "plain")
    runs["s13"] = X.runs_from_emb(emb / "soup_S13.pt", "plain")
    runs["s13_tta"] = X.runs_from_emb(emb / "soup_S13.pt", "tta")
    return runs


def systems(ctx: X.Ctx, runs: dict[str, list[X.Run]]) -> dict[str, dict]:
    """CMMD-only evaluation of the headline systems on (possibly restricted) ctx."""
    res = {k: X.evaluate(ctx, runs[k], w=1.0, splits=("cmmd",)) for k in ("ft", "steer", "kd", "yoto", "s7_ingr", "s7", "s13")}
    res["s13_final"] = X.evaluate(ctx, runs["s13_tta"], w=1.0, aqe=True, splits=("cmmd",))
    res["steer_w05"] = X.evaluate(ctx, runs["steer"], w=0.5, splits=("cmmd",))
    return res


PAIRS = [("steer_vs_ft", "ft", "steer"), ("kd_vs_steer", "steer", "kd"), ("s7_vs_ingr", "s7_ingr", "s7"),
         ("s13_vs_s7", "s7", "s13"), ("s13final_vs_ft", "ft", "s13_final"), ("steer_vs_yoto", "yoto", "steer"),
         ("steer_w05_vs_w1", "steer", "steer_w05")]


def summarise(ctx: X.Ctx, runs: dict[str, list[X.Run]]) -> dict:
    res = systems(ctx, runs)
    out = {"n": len(ctx.metas["cmmd"]), "malignant": int(ctx.mal.sum()),
           "m": {k: {kk: v["cmmd"]["m"].get(kk) for kk in KEYS} for k, v in res.items()},
           "paired": {name: X.compare(ctx, res[a], res[b])["cmmd"] for name, a, b in PAIRS},
           "s_auc": X.s_auc(ctx, runs["steer"])}
    return out


def sub(ctx: X.Ctx, runs: dict[str, list[X.Run]], idx: np.ndarray) -> tuple[X.Ctx, dict[str, list[X.Run]]]:
    sc = X.sub_ctx(ctx, idx)
    sr = {}
    for k, rr in runs.items():
        sr[k] = []
        for r, s in zip(rr, X.sub_runs(rr, "cmmd", idx)):
            s.emb = {**r.emb, "cmmd": s.emb["cmmd"]}  # keep val for the alphaQE choice
            sr[k].append(s)
    return sc, sr


def box_robustness() -> dict:
    txt = (OUT_ROOT / "logs" / "box_robustness_stage0-3.log").read_text(encoding="utf-8", errors="ignore")
    out, cur = {}, None
    for line in txt.splitlines():
        m = re.match(r"== (\S+) \(seed mean, n=(\d+)\)", line)
        if m:
            cur = m.group(1)
            out[cur] = {"n": int(m.group(2))}
            continue
        m = re.match(r"\s+w=([\d.]+)\s+orig ([\d.]+)/([\d.]+)\s+exp1\.25 ([\d.]+)/([\d.]+) \(([-+\d.]+)\)\s+exp1\.5 ([\d.]+)/([\d.]+) \(([-+\d.]+)\)\s+shift ([\d.]+)/([\d.]+) \(([-+\d.]+)\)", line)
        if m and cur:
            g = [float(x) for x in m.groups()]
            out[cur][f"w{g[0]:.1f}"] = {"orig": {"J": g[1], "MAD5": g[2]}, "exp1.25": {"J": g[3], "MAD5": g[4], "dJ": g[5]},
                                        "exp1.5": {"J": g[6], "MAD5": g[7], "dJ": g[8]}, "shift15": {"J": g[9], "MAD5": g[10], "dJ": g[11]}}
    return out


def main() -> None:
    ctx = X.Ctx()
    runs = load_runs(ctx)
    ids = np.array([str(m["bbox_id"]) for m in ctx.metas["cmmd"]])
    bad = np.isin(ids, list(MIRRORED))
    assert bad.sum() == 6, bad.sum()
    u8 = X.CMMD().array("tight_224")[[i for i, m in enumerate(X.CMMD().metas) if m["finding_categories"] in X.L3]]
    R: dict = {"mirrored": {"ids": sorted(MIRRORED), "crop_means": [float(u8[i].mean()) for i in np.where(bad)[0]]}}

    full = summarise(ctx, runs)
    sc, sr = sub(ctx, runs, np.where(~bad)[0])
    excl = summarise(sc, sr)
    diffs = {k: {kk: (excl["m"][k][kk] - full["m"][k][kk]) if full["m"][k][kk] is not None else None for kk in KEYS} for k in full["m"]}
    flat = [abs(v) for d in diffs.values() for v in d.values() if v is not None]
    R["mirrored"].update({"full": full, "excluded": excl, "diff": diffs, "max_abs_diff": float(max(flat))})
    print(f"mirrored: max |metric change| after removing the 6 lesions = {max(flat):.4f}")
    for name in excl["paired"]:
        a, b = full["paired"][name], excl["paired"][name]
        print(f"  {name:16s} dJ {a['dJ']:+.4f} (p {a['dJ_p']:.3f}) -> {b['dJ']:+.4f} (p {b['dJ_p']:.3f})")
    print(f"  s_auc {full['s_auc']['auc']:.4f} -> {excl['s_auc']['auc']:.4f}")

    R["halves"] = {}
    for hn, mask in ctx.halves.items():
        hc, hr = sub(ctx, runs, np.where(mask)[0])
        R["halves"][hn] = summarise(hc, hr)
        h = R["halves"][hn]
        print(f"half {hn}: n={h['n']}  s_auc {h['s_auc']['auc']:.3f} (B4 {h['s_auc']['auc_birads4']:.3f})")
        for name, p in h["paired"].items():
            extra = f"  dMAD5 {p.get('dMAD5', float('nan')):+.3f} (p {p.get('dMAD5_p', float('nan')):.3f})"
            if "dkNN_AUC" in p:
                extra += f"  dkNN {p['dkNN_AUC']:+.3f} (p {p['dkNN_AUC_p']:.3f})"
            print(f"  {name:16s} dJ {p['dJ']:+.4f} (p {p['dJ_p']:.3f}){extra}")

    R["box"] = box_robustness()
    OUT.write_text(json.dumps(R, indent=1, default=X._json), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
