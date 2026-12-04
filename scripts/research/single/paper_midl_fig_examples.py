"""MIDL results figure: the same query retrieved at w = 1 (finding type) and w = 0.5 (finding + suspicion).

  python paper_midl_fig_examples.py --queries 308 168 338 --out paper/midl2027/steer/figures/fig_examples.pdf

Model: S3-STEER seed 42 (same as Fig. 1), VinDr-Mammo test split, same-patient gallery lesions excluded.
Query indices come from render_steer_examples.py (largest BI-RADS gain at w = 0.5 with all neighbours sharing a finding).
BI-RADS badges equal to the query's are orange, others grey.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from ftlib import OUT_ROOT, birads_value, steer_sim  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
from featlib import eligibility  # noqa: E402
from rcache import CACHE  # noqa: E402
from task3 import Task3  # noqa: E402

NAME = {"Mass": "Mass", "Suspicious Calcification": "Calc.", "Architectural Distortion": "Dist."}
ORANGE, GREY = "#E8833A", "#9A9A9A"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, nargs="+", required=True)
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    d = OUT_ROOT / "S3-STEER" / "seed42"
    st = torch.load(d / "eval.pt", weights_only=False)["test"]["emb"]
    rho = json.loads((d / "metrics.json").read_text(encoding="utf-8"))["rho"]
    t = Task3()
    metas = t.metas["test"]
    imgs = np.load(CACHE / "tight_224.npy", mmap_mode="r")[t.idx["test"]]
    elig = eligibility(metas, metas)
    b = np.array([birads_value(m.get("birads")) for m in metas])
    top = {}
    for w in (1.0, a.w):
        sim = steer_sim(st["z"], st["s"].float(), w, rho).masked_fill(~elig, float("-inf"))
        top[w] = sim.topk(5, dim=1).indices.numpy()

    def finding(m: dict[str, object]) -> str:
        return " + ".join(NAME[x] for x in str(m["finding_categories"]).split("|") if x in NAME)

    plt.rcParams.update({"font.family": "serif", "font.size": 7})
    n = len(a.queries)
    fig = plt.figure(figsize=(6.3, 2.2 * n))
    gs = GridSpec(2 * n, 7, figure=fig, width_ratios=[0.55, 1.15, 1, 1, 1, 1, 1],
                  wspace=0.06, hspace=0.32, left=0.01, right=0.99, top=0.97, bottom=0.045)

    def badge(ax, text: str, colour: str) -> None:
        ax.text(0.5, -0.04, text, transform=ax.transAxes, ha="center", va="top", fontsize=6.5, color="white",
                bbox=dict(boxstyle="round,pad=0.18", fc=colour, ec="none"))

    for r, qi in enumerate(a.queries):
        qa = fig.add_subplot(gs[2 * r:2 * r + 2, 1])
        qa.imshow(imgs[qi], cmap="gray")
        qa.set_title("Query", fontsize=7.5, fontweight="bold", pad=2)
        qa.set_xticks([]), qa.set_yticks([])
        for sp in qa.spines.values():
            sp.set_color(ORANGE), sp.set_linewidth(1.6)
        badge(qa, f"{finding(metas[qi])}, BI-RADS {int(b[qi])}", ORANGE)
        for k, (w, lab) in enumerate(((1.0, "$w=1$\nsame\nfinding"), (a.w, f"$w={a.w:g}$\n+ similar\nsuspicion"))):
            la = fig.add_subplot(gs[2 * r + k, 0])
            la.axis("off")
            la.text(0.5, 0.5, lab, ha="center", va="center", fontsize=7, linespacing=1.15)
            for c, gi in enumerate(top[w][qi]):
                ax = fig.add_subplot(gs[2 * r + k, c + 2])
                ax.imshow(imgs[gi], cmap="gray")
                ax.axis("off")
                badge(ax, f"{finding(metas[gi])}, B{int(b[gi])}", ORANGE if b[gi] == b[qi] else GREY)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=300)
    fig.savefig(Path(a.out).with_suffix(".png"), dpi=150)
    print("saved", a.out)
    for qi in a.queries:
        print(qi, int(b[qi]), [int(b[j]) for j in top[1.0][qi]], [int(b[j]) for j in top[a.w][qi]])


if __name__ == "__main__":
    main()
