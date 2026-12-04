"""Figures of the paper (paper/midl2027/steer/figures). Data: results/research_2026_09/single/paper_v4/numbers.json (written by
paper_v4_export.py tables) and the eval.pt embeddings of the runs.

  python paper_v4_figs.py            # fig_method, fig_steer, fig_axis  (.pdf + .png)

fig_method  the pipeline and one VinDr-Mammo test query with its top-4 neighbours at w = 1 and at w = .3 (STEER, seed 42).
            The query is chosen by a fixed rule: the largest drop in BI-RADS MAD@5 from w = 1 to w = .3 among queries whose
            top-4 at w = .3 all share a finding with the query (ties: lowest index).
fig_steer   finding J against BI-RADS MAD@5 along w (VinDr test, CMMD) and the CMMD case-based malignancy AUC along w.
fig_axis    the suspicion axis s on CMMD (seed mean of the standardised s of the three STEER runs) by BI-RADS category and
            biopsy result, with the within-category AUC.
Palette: the validated reference palette of the dataviz skill (categorical slots in fixed order; neutral grey for the
reference model); every series is also direct-labelled and has its own marker.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from ftlib import OUT_ROOT, auc, birads_value, steer_sim  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
from external_cmmd import CMMD  # noqa: E402
from featlib import eligibility  # noqa: E402
from rcache import CACHE  # noqa: E402
from task3 import L3, Task3  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
FIG = ROOT / "paper" / "midl2027" / "steer" / "figures"
NUM = OUT_ROOT / "paper_v4" / "numbers.json"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
C1, C2, C3, C4, C5, C6, REFC = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#8a8985"
SHORT = {"Mass": "Mass", "Suspicious Calcification": "Calc.", "Architectural Distortion": "Dist."}
TEXTW = 4.80  # LNCS text width in inches (12.2 cm)


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "pdf.fonttype": 42,
                         "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "axes.linewidth": 0.6})
    return plt


def style(ax) -> None:
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, width=0.6, length=2.5)
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, facecolor=SURF, bbox_inches="tight", pad_inches=0.02)
    print("saved", FIG / f"{name}.pdf")


# ----------------------------------------------------------------------------------------------------------------------

def fig_steer(N: dict) -> None:
    plt = setup()
    C = N["curves"]
    S = N["systems"]
    series = [("steer", C1, "o", "STEER"), ("kd", C2, "s", "STEER+$L_{KL}$"), ("axis", C3, "^", "post-hoc axis")]
    if "yoto" in C:  # S15: loss-conditional baseline (network conditioned on w), slot 6 of the fixed palette order
        series.append(("yoto", C6, "v", "YOTO"))
    fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 1.6), gridspec_kw={"width_ratios": [1, 1, 0.9], "wspace": 0.48})
    ws_show = [f"{w:.1f}" for w in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)]
    for ax, sp, title in ((axes[0], "test", "(a) VinDr-Mammo test"), (axes[1], "cmmd", "(b) CMMD, no adaptation")):
        style(ax)
        for key, col, mk, lab in series:
            c = C[key][sp]
            x = [c[w]["MAD5"] for w in ws_show]
            y = [c[w]["J"] for w in ws_show]
            ax.plot(x, y, color=col, lw=1.0, marker=mk, ms=2.4, mec=SURF, mew=0.3, zorder=3, label=lab)
            if key == "steer":
                off, ha = ((1, 3), "left") if key == "steer" else ((0, -9), "center")
                ax.annotate("$w$=1", (x[0], y[0]), xytext=off, textcoords="offset points", fontsize=5.5, color=col, ha=ha)
        # the fixed two-objective model, retrained for each loss weight lambda (dashed: a front of separate models)
        lam = [(k, l) for k, l in (("emd03", "0.3"), ("emd", "1")) if k in S]  # lambda = 3: far below, in the text
        xs, ys = [S[k][sp]["MAD5"] for k, _ in lam], [S[k][sp]["J"] for k, _ in lam]
        ax.plot(xs, ys, ls=(0, (3, 1.5)), lw=0.9, marker="D", ms=3.4, color=C4, mec=SURF, mew=0.4, zorder=4,
                label="BI-RADS head, $\\lambda$=" + ", ".join(l for _, l in lam))
        if "graded" in S:  # one embedding trained at a fixed trade-off (w = .7)
            m = S["graded"][sp]
            ax.plot([m["MAD5"]], [m["J"]], ls="none", marker="P", ms=4.2, color=C5, mec=SURF, mew=0.4, zorder=4,
                    label="graded, $w$=0.7")
        m = S["ft"][sp]
        ax.plot([m["MAD5"]], [m["J"]], ls="none", marker="X", ms=3.8, color=REFC, mec=SURF, mew=0.4, zorder=4, label="FT")
        ax.invert_xaxis()
        ax.set_xlabel("BI-RADS MAD@5")
        ax.set_title(title, loc="left", color=INK, fontsize=7)
    axes[0].set_ylabel("finding retrieval $J$")
    ax = axes[2]
    style(ax)
    wv = [float(w) for w in ws_show]
    for key, col, mk, lab in series:
        c = C[key]["cmmd"]
        ax.plot(wv, [c[w]["kNN_AUC"] for w in ws_show], color=col, lw=1.0, marker=mk, ms=2.4, mec=SURF, mew=0.3, zorder=3)
    for key, col in (("emd", C4), ("graded", C5), ("ft", REFC)):
        if key in S:
            ax.axhline(S[key]["cmmd"]["kNN_AUC"], color=col, lw=0.9, ls=(0, (3, 1.5)), zorder=2)
    ax.invert_xaxis()
    ax.set_xlabel("query-time weight $w$")
    ax.set_ylabel("kNN malignancy AUC")
    ax.set_title("(c) CMMD, biopsy of neighbours", loc="left", color=INK, fontsize=7)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(h), frameon=False, bbox_to_anchor=(0.5, 1.1),
               handlelength=1.5, columnspacing=1.2, handletextpad=0.4)
    save(fig, "fig_steer")
    plt.close(fig)


def fig_axis(N: dict) -> None:
    plt = setup()
    cm = [m for m in CMMD().metas if m["finding_categories"] in L3]
    b = np.array([birads_value(m.get("birads")) for m in cm])
    mal = np.array([m["pathology"] == "Malignant" for m in cm])
    S = []
    for d in sorted(p for p in (OUT_ROOT / "S3-STEER").glob("seed*") if (p / "eval.pt").exists()):
        v = torch.load(d / "eval.pt", weights_only=False)["cmmd"]["emb"]["s"].numpy()
        S.append((v - v.mean()) / v.std())
    s = np.mean(S, 0)
    fig, ax = plt.subplots(figsize=(TEXTW * 0.47, 1.62))
    style(ax)
    rng = np.random.default_rng(0)
    cats = (2, 3, 4, 5)
    for i, k in enumerate(cats):
        for j, (sel, col, lab) in enumerate(((~mal, C1, "benign"), (mal, C2, "malignant"))):
            v = s[(b == k) & sel]
            pos = i + (j - 0.5) * 0.36
            if len(v) >= 10:
                bp = ax.boxplot([v], positions=[pos], widths=0.3, patch_artist=True, showfliers=False,
                                medianprops={"color": INK, "lw": 0.9}, whiskerprops={"color": INK2, "lw": 0.6},
                                capprops={"color": INK2, "lw": 0.6}, boxprops={"lw": 0.6})
                bp["boxes"][0].set_facecolor(col)
                bp["boxes"][0].set_alpha(0.45)
                bp["boxes"][0].set_edgecolor(col)
            ax.scatter(pos + rng.uniform(-0.1, 0.1, len(v)), v, s=1.0, color=col, alpha=0.3 if len(v) >= 10 else 0.9,
                       lw=0, zorder=2, label=lab if i == 2 else None)
        sel = b == k
        a = auc(s[sel], mal[sel])
        ok = np.isfinite(a) and min((~mal[sel]).sum(), mal[sel].sum()) >= 10
        ax.text(i, 3.05, (("AUC " if i == 0 else "") + f"{a:.2f}") if ok else "--", ha="center", fontsize=6, color=INK)
    ax.set_xticks(range(len(cats)), [f"{k}\n{int((~mal & (b == k)).sum())}/{int((mal & (b == k)).sum())}" for k in cats])
    ax.set_yticks([-3, -2, -1, 0, 1, 2])
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(-3.1, 3.5)
    ax.set_xlabel("CMMD BI-RADS (benign/malignant $n$)")
    ax.set_ylabel("suspicion axis $s$ (standardised)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=C1, ec=C1, alpha=0.6, label="benign"), Patch(fc=C2, ec=C2, alpha=0.6, label="malignant")],
              loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False, handlelength=1.0, handletextpad=0.4)
    save(fig, "fig_axis")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------

def pick_query(z: torch.Tensor, s: torch.Tensor, rho: float, metas: list[dict], w_lo: float, k: int = 4) -> tuple[int, dict]:
    elig = eligibility(metas, metas)
    b = np.array([birads_value(m.get("birads")) for m in metas])
    top = {}
    for w in (1.0, w_lo):
        top[w] = steer_sim(z, s, w, rho).masked_fill(~elig, float("-inf")).topk(k, dim=1).indices.numpy()
    fsets = [set(str(m["finding_categories"]).split("|")) for m in metas]
    gain = np.abs(b[top[1.0]] - b[:, None]).mean(1) - np.abs(b[top[w_lo]] - b[:, None]).mean(1)
    ok = np.array([all(fsets[j] & fsets[i] for j in top[w_lo][i]) and all(fsets[j] & fsets[i] for j in top[1.0][i])
                   for i in range(len(metas))])
    order = [i for i in np.argsort(-gain, kind="stable") if ok[i]]
    return int(order[0]), top


def fig_method() -> None:
    plt = setup()
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    t = Task3()
    metas = t.metas["test"]
    imgs = np.load(CACHE / "tight_224.npy", mmap_mode="r")[t.idx["test"]]
    d = OUT_ROOT / "S3-STEER" / "seed42"
    st = torch.load(d / "eval.pt", weights_only=False)["test"]["emb"]
    rho = json.loads((d / "metrics.json").read_text(encoding="utf-8"))["rho"]
    w_lo = 0.3
    q, top = pick_query(st["z"], st["s"].float(), rho, metas, w_lo)

    def finding(m: dict) -> str:
        return "+".join(SHORT[x] for x in str(m["finding_categories"]).split("|") if x in SHORT)

    bq = birads_value(metas[q].get("birads"))
    fig = plt.figure(figsize=(TEXTW, 2.0))
    gs = fig.add_gridspec(3, 7, width_ratios=[3.7, 0.28, 1, 1, 1, 1, 1], height_ratios=[0.62, 1, 1], wspace=0.05, hspace=0.3)
    # (a) training: crop -> encoder -> (z, s) -> losses; label-free teacher -> L_KD; weight-space soup of K runs
    ax = fig.add_subplot(gs[:, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f3f2ef", ec=INK2, fs=5.5, axx=None):
        a_ = axx or ax
        a_.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.02", fc=fc, ec=ec, lw=0.6))
        a_.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.15)

    def arrow(p, q_, axx=None, color=INK2, ls="-"):
        (axx or ax).add_patch(FancyArrowPatch(p, q_, arrowstyle="-|>", mutation_scale=5.5, lw=0.6, color=color, ls=ls,
                                              shrinkA=0, shrinkB=0))

    iax = ax.inset_axes([0.0, 0.8, 0.17, 0.19])
    iax.imshow(imgs[q], cmap="gray")
    iax.set_xticks([])
    iax.set_yticks([])
    for sp_ in iax.spines.values():
        sp_.set_color(INK2)
        sp_.set_linewidth(0.6)
    arrow((0.18, 0.895), (0.25, 0.895))
    box(0.25, 0.845, 0.5, 0.1, "DINOv2-B + LoRA")
    arrow((0.42, 0.845), (0.31, 0.72))
    arrow((0.58, 0.845), (0.69, 0.72))
    box(0.2, 0.62, 0.22, 0.1, "$z$", fc="#e8f0fb", ec=C1, fs=6.4)
    box(0.58, 0.62, 0.22, 0.1, "$s$", fc="#fdeee6", ec=C2, fs=6.4)
    box(0.0, 0.62, 0.15, 0.1, "$L_{find}$")
    arrow((0.2, 0.67), (0.155, 0.67))
    box(0.85, 0.62, 0.15, 0.1, "$L_{CL}$")
    arrow((0.8, 0.67), (0.845, 0.67))
    box(0.2, 0.37, 0.66, 0.14, "$L_{steer}$: $\\mathrm{sim}_w$ matched to $R_w$\n$w\\sim U(0,1)$ per anchor")
    arrow((0.36, 0.62), (0.42, 0.515))
    arrow((0.64, 0.62), (0.6, 0.515))
    box(0.0, 0.1, 0.2, 0.12, "$L_{KL}$")
    box(0.32, 0.1, 0.62, 0.12, "teacher: 9 frozen\nencoders, no labels", fc="#ffffff")
    arrow((0.32, 0.16), (0.205, 0.16))
    arrow((0.24, 0.62), (0.12, 0.225))
    ax.text(0.0, 0.0, "$K$ runs averaged in weight space $\\rightarrow$ one model", ha="left", va="bottom", fontsize=5.3, color=INK2)
    # (b) query time: the dial and an example
    dax = fig.add_subplot(gs[0, 2:])
    dax.set_xlim(0, 1)
    dax.set_ylim(0, 1)
    dax.axis("off")
    dax.text(0.0, 0.8, r"$\mathrm{sim}_w=w\,\cos(z_i,z_j)+(1-w)\,k_\rho(s_i,s_j)$", ha="left", va="center", fontsize=6.2, color=INK)
    x0, x1 = 0.17, 0.55
    dax.plot([x0, x1], [0.3, 0.3], color=INK2, lw=1.0, solid_capstyle="round")
    knob = x0 + (1 - w_lo) * (x1 - x0)
    dax.plot([knob], [0.3], marker="o", ms=4.5, color=C2, mec=INK, mew=0.5)
    dax.text(knob, 0.45, f"$w$={w_lo:g}", ha="center", va="bottom", fontsize=5.4, color=INK)
    dax.text(x0 - 0.02, 0.3, "findings", ha="right", va="center", fontsize=5.6, color=INK2)
    dax.text(x1 + 0.02, 0.3, "suspicion", ha="left", va="center", fontsize=5.6, color=INK2)
    dax.text(x0, 0.0, "$w$=1", ha="center", va="bottom", fontsize=5.2, color=INK2)
    dax.text(x1, 0.0, "$w$=0", ha="center", va="bottom", fontsize=5.2, color=INK2)
    dax.text(0.76, 0.3, "gallery embedded\nonce; reader sets $w$", ha="left", va="center", fontsize=5.4, color=INK2, linespacing=1.15)
    for r, w in enumerate((1.0, w_lo)):
        a0 = fig.add_subplot(gs[r + 1, 2])
        for c, gi in enumerate([q] + list(top[w][q])):
            a = a0 if c == 0 else fig.add_subplot(gs[r + 1, 2 + c])
            a.imshow(imgs[gi], cmap="gray")
            a.set_xticks([])
            a.set_yticks([])
            bg = birads_value(metas[gi].get("birads"))
            a.set_title("query" if c == 0 else finding(metas[gi]), fontsize=5.6, color=INK, pad=1.2,
                        fontweight="bold" if c == 0 else "normal")
            a.text(0.05, 0.94, f"B{int(bg)}", transform=a.transAxes, ha="left", va="top", fontsize=5.8, color="white",
                   fontweight="bold", bbox={"boxstyle": "round,pad=0.18", "fc": C2 if (c > 0 and bg == bq) else "#202020",
                                            "alpha": 0.9, "lw": 0})
            for sp_ in a.spines.values():
                sp_.set_visible(c == 0)
                sp_.set_color(INK)
                sp_.set_linewidth(1.0)
        bb = a0.get_position()
        fig.text(bb.x0 - 0.012, (bb.y0 + bb.y1) / 2, f"$w$ = {w:g}", rotation=90, ha="right", va="center", fontsize=6.4, color=INK)
    top_y = dax.get_position().y1 + 0.02
    fig.text(ax.get_position().x0, top_y, "(a) training", fontsize=7, color=INK, va="bottom")
    fig.text(dax.get_position().x0 - 0.03, top_y, "(b) query time", fontsize=7, color=INK, va="bottom")
    save(fig, "fig_method")
    plt.close(fig)
    print("method query index", q, finding(metas[q]), "B", bq, {w: [(finding(metas[g]), birads_value(metas[g].get('birads'))) for g in top[w][q]] for w in top})


if __name__ == "__main__":
    N = json.loads(NUM.read_text(encoding="utf-8"))
    which = sys.argv[1:] or ["steer", "axis", "method"]
    if "steer" in which:
        fig_steer(N)
    if "axis" in which:
        fig_axis(N)
    if "method" in which:
        fig_method()
