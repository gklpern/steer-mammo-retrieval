"""Figure 1 of paper v4 (overview): a vector TikZ figure with real VinDr-Mammo images.

  python paper_v4_fig1.py     # exports the image assets to paper/midl2027/steer/figures/fig1/, writes the first
                              # version figures/fig_overview.tex and compiles it with tectonic (on PATH or $TECTONIC)

The MIDL figure is figures/fig_overview_v2.tex, a hand-arranged layout of the same assets (figures/fig1/); compile it
with `tectonic fig_overview_v2.tex` in the figures folder after running this script.

Content (no value is typed by hand):
  (a) training: the query's full view (from the DICOM, same window as the crops) with its box, the tight
      crop, the encoder, the two outputs drawn from data (a t-SNE of the test embeddings z coloured by finding; the
      standardised axis s of the test lesions by BI-RADS), the objective and the two recipes (teacher, soup);
  (b) query time: the dial, the steerable similarity and one VinDr-Mammo test query with its top-4 at w = 1 and w = .3.
The query is chosen by the rule of paper_v4_figs.pick_query (largest drop of BI-RADS MAD@5 from w = 1 to w = .3 among
queries whose top-4 all share a finding with the query; STEER seed 42).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent))
from ftlib import OUT_ROOT, birads_value  # noqa: E402
from paper_v4_figs import SHORT, pick_query  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2] / "eval"))
from build_research_cache import IMAGES_ROOT  # noqa: E402
from rcache import CACHE  # noqa: E402
from task3 import Task3  # noqa: E402
from zero_shot_roi_retrieval import find_dicom, read_dicom_uint8  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
FIG = ROOT / "paper" / "midl2027" / "steer" / "figures"
ASSETS = FIG / "fig1"
TECTONIC = os.environ.get("TECTONIC") or shutil.which("tectonic") or "tectonic"
W_LO = 0.3
FIND_COL = {"Mass": "cblue", "Suspicious Calcification": "caqua", "Architectural Distortion": "cmag"}


def finding(m: dict) -> str:
    return "+".join(SHORT[x] for x in str(m["finding_categories"]).split("|") if x in SHORT)


def main_finding(m: dict) -> str:
    """Colour class of a lesion in the z plot: the rarest of its findings."""
    f = str(m["finding_categories"]).split("|")
    for k in ("Architectural Distortion", "Suspicious Calcification", "Mass"):
        if k in f:
            return k
    return "Mass"


def export_full(meta: dict) -> tuple[str, tuple[float, float, float, float], float]:
    """The breast region of the query's full view (downsampled), and the lesion box in [0, 1] image coordinates
    (x0, y0, x1, y1 with y measured from the bottom, as in TikZ)."""
    im = read_dicom_uint8(find_dicom(IMAGES_ROOT, str(meta["study_id"]), str(meta["image_id"])))
    bright = im > 25
    rows = np.where(bright.mean(1) > 0.02)[0]
    cols = np.where(bright.mean(0) > 0.02)[0]
    r0, r1 = max(0, rows[0] - 20), min(im.shape[0], rows[-1] + 20)
    c0, c1 = max(0, cols[0] - 20), min(im.shape[1], cols[-1] + 20)
    crop = im[r0:r1, c0:c1]
    h = 720
    small = Image.fromarray(crop).resize((round(crop.shape[1] * h / crop.shape[0]), h), Image.LANCZOS)
    small.save(ASSETS / "full.jpg", quality=92)
    H, W = crop.shape
    bx0, by0 = float(meta["x_min"]) - c0, float(meta["y_min"]) - r0
    bx1, by1 = float(meta["x_max"]) - c0, float(meta["y_max"]) - r0
    # at least 7% of the height so that the box stays visible in the thumbnail
    cx, cy, half = (bx0 + bx1) / 2, (by0 + by1) / 2, max((bx1 - bx0), (by1 - by0), 0.07 * H) / 2
    box = ((cx - half) / W, 1 - (cy + half) / H, (cx + half) / W, 1 - (cy - half) / H)
    return "fig1/full.jpg", box, W / H


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    t = Task3()
    metas = t.metas["test"]
    imgs = np.load(CACHE / "tight_224.npy", mmap_mode="r")[t.idx["test"]]
    d = OUT_ROOT / "S3-STEER" / "seed42"
    st = torch.load(d / "eval.pt", weights_only=False)["test"]["emb"]
    z, s = st["z"].float(), st["s"].float()
    rho = json.loads((d / "metrics.json").read_text(encoding="utf-8"))["rho"]
    q, top = pick_query(z, s, rho, metas, W_LO)
    bq = birads_value(metas[q].get("birads"))

    full, box, aspect = export_full(metas[q])
    tiles = {}
    for r, w in enumerate((1.0, W_LO)):
        tiles[w] = []
        for c, gi in enumerate([q] + [int(x) for x in top[w][q]]):
            name = f"fig1/r{r}c{c}.png"
            Image.fromarray(np.asarray(imgs[gi])).save(FIG / name)
            bg = birads_value(metas[gi].get("birads"))
            tiles[w].append({"file": name, "birads": int(bg), "finding": finding(metas[gi]), "same": c > 0 and bg == bq,
                             "query": c == 0})

    # (a) data plots: t-SNE of z (cosine; finding colours) and the standardised s by BI-RADS
    from sklearn.manifold import TSNE
    pc = TSNE(n_components=2, perplexity=30, metric="cosine", init="pca", random_state=0).fit_transform(z.numpy())
    pc = pc - (np.percentile(pc, 95, axis=0) + np.percentile(pc, 5, axis=0)) / 2    # centre of the bulk
    pc = 0.86 * pc / np.percentile(np.linalg.norm(pc, axis=1), 90)                 # 90% of the points within r = .86
    pc = pc * np.minimum(1.0, 0.95 / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-9))   # rest on the rim
    zs = ((s - s.mean()) / s.std()).numpy()
    b = np.array([birads_value(m.get("birads")) for m in metas])
    rng = np.random.default_rng(0)
    order = rng.permutation(len(metas))
    zdots = "\n".join(f"\\fill[{FIND_COL[main_finding(metas[i])]}] ({pc[i, 0]:.3f},{pc[i, 1]:.3f}) circle (0.5pt);" for i in order)
    sdots = []
    for i in order:
        if b[i] in (3, 4, 5):
            x = 0.165 + 0.885 * float(np.clip(zs[i], -2.4, 2.4)) / 2.4      # [-0.72, 1.05]: room for the row labels
            y = {3: -1, 4: 0, 5: 1}[int(b[i])] + rng.uniform(-0.28, 0.28)
            sdots.append(f"\\fill[b{int(b[i])}] ({x:.3f},{y:.3f}) circle (0.48pt);")

    def tile_nodes(w: float, row: int) -> str:
        out = []
        for c, tl in enumerate(tiles[w]):
            nm = f"t{row}{c}"
            x = c * 0.98
            frame = "draw=ink, line width=0.9pt" if tl["query"] else "draw=line, line width=0.3pt"
            out.append(f"\\node[inner sep=0pt, {frame}, anchor=north west] ({nm}) at ({x:.2f},0) "
                       f"{{\\includegraphics[width=0.92cm]{{{tl['file']}}}}};")
            col = "corange" if tl["same"] else ("ink" if tl["query"] else "cbadge")
            out.append(f"\\node[badge, fill={col}, anchor=north west] at ($({nm}.north west)+(0.03,-0.03)$) {{B{tl['birads']}}};")
            out.append(f"\\node[fbar, anchor=south] at ({nm}.south) {{{tl['finding']}}};")
        return "\n".join(out)

    tex = TEMPLATE
    for k, v in {"@@FULL@@": full, "@@BX0@@": f"{box[0]:.4f}", "@@BY0@@": f"{box[1]:.4f}", "@@BX1@@": f"{box[2]:.4f}",
                 "@@BY1@@": f"{box[3]:.4f}", "@@QCROP@@": tiles[1.0][0]["file"], "@@ZDOTS@@": zdots,
                 "@@SDOTS@@": "\n".join(sdots), "@@ROW1@@": tile_nodes(1.0, 0), "@@ROW2@@": tile_nodes(W_LO, 1),
                 "@@WLO@@": f"{W_LO:g}", "@@ANG@@": f"{180 * W_LO:.1f}"}.items():
        tex = tex.replace(k, v)
    out = FIG / "fig_overview.tex"
    out.write_text(tex, encoding="utf-8")
    r = subprocess.run([str(TECTONIC), "-X", "compile", out.name], cwd=FIG, capture_output=True, text=True)
    print(r.stdout[-400:], r.stderr[-1500:])
    print("query", q, finding(metas[q]), "B", bq, {w: [(tl["finding"], tl["birads"]) for tl in tiles[w][1:]] for w in tiles})


TEMPLATE = r"""% Figure 1 of paper v4, generated by scripts/research/single/paper_v4_fig1.py (do not edit by hand)
\documentclass[border=1pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage[scaled=0.92]{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{amsmath}
\usepackage{sansmath}
\sansmath
\usepackage{graphicx}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,calc,positioning,shapes.geometric}
\definecolor{ink}{HTML}{1F1E1C}
\definecolor{ink2}{HTML}{57564F}
\definecolor{line}{HTML}{C3C2B7}
\definecolor{panel}{HTML}{F6F5F1}
\definecolor{cblue}{HTML}{2A78D6}
\definecolor{cblueL}{HTML}{E6EFFB}
\definecolor{corange}{HTML}{EB6834}
\definecolor{corangeL}{HTML}{FDEDE5}
\definecolor{caqua}{HTML}{1BAF7A}
\definecolor{cmag}{HTML}{D55181}
\definecolor{cbadge}{HTML}{3A3936}
\definecolor{b3}{HTML}{F2B08F}
\definecolor{b4}{HTML}{EB6834}
\definecolor{b5}{HTML}{9E3812}
\newcommand{\sm}{\fontsize{6.2}{7.2}\selectfont}
\newcommand{\nm}{\fontsize{7}{8.2}\selectfont}
\tikzset{
  arr/.style={-{Stealth[length=3.2pt,width=2.6pt]}, line width=0.55pt, draw=ink2},
  blk/.style={rounded corners=2.5pt, draw=line, fill=white, line width=0.4pt, align=center, inner sep=2.5pt},
  badge/.style={rounded corners=1.2pt, inner sep=1.1pt, text=white, font=\fontsize{5.4}{5.4}\selectfont\bfseries},
  fbar/.style={fill=black, fill opacity=0.55, text opacity=1, text=white, inner sep=0.7pt, minimum width=0.92cm,
               font=\fontsize{5}{5}\selectfont},
}
\begin{document}
\begin{tikzpicture}[x=1cm, y=1cm]
% ---------------- panels
\fill[panel, rounded corners=4pt] (0,0) rectangle (6.45,5.55);
\fill[panel, rounded corners=4pt] (6.6,0) rectangle (12.2,5.55);
\node[anchor=north west, font=\nm\bfseries, text=ink] at (0.1,5.48) {(a) Training: one model for every $w$};
\node[anchor=north west, font=\nm\bfseries, text=ink] at (6.7,5.48) {(b) Query time: the reader sets $w$};

% ---------------- (a) data flow
\node[anchor=south west, inner sep=0pt, draw=line, line width=0.3pt] (mg) at (0.18,2.86) {\includegraphics[height=2.05cm]{@@FULL@@}};
\begin{scope}[shift={(mg.south west)}, x={($(mg.south east)-(mg.south west)$)}, y={($(mg.north west)-(mg.south west)$)}]
  \draw[corange, line width=0.7pt] (@@BX0@@,@@BY0@@) rectangle (@@BX1@@,@@BY1@@);
  \coordinate (bne) at (@@BX1@@,@@BY1@@);
  \coordinate (bse) at (@@BX1@@,@@BY0@@);
\end{scope}
\node[anchor=north, font=\sm, text=ink2] at (mg.south) {mammogram};
\node[inner sep=0pt, draw=corange, line width=0.7pt] (crop) at (2.5,3.92) {\includegraphics[width=1.0cm]{@@QCROP@@}};
\draw[corange!70, line width=0.35pt] (bne) -- (crop.north west);
\draw[corange!70, line width=0.35pt] (bse) -- (crop.south west);
\node[anchor=north, font=\sm, text=ink2, align=center] at (crop.south) {lesion crop};
\node[trapezium, shape border rotate=270, trapezium stretches=true, minimum width=1.35cm, minimum height=1.05cm,
      draw=ink2, fill=white, line width=0.5pt, align=center, font=\sm, inner sep=1pt] (enc) at (3.82,3.92)
      {DINOv2-B\\[-0.5pt]{\color{ink2}+ LoRA}};
\draw[arr] (crop.east) -- (enc.west);
% z: t-SNE of the test embeddings, coloured by finding
\begin{scope}[shift={(5.74,4.3)}, x=0.54cm, y=0.54cm]
  \fill[white] (0,0) circle (1.08);
  \draw[cblue, line width=0.5pt] (0,0) circle (1.08);
  @@ZDOTS@@
\end{scope}
\node[font=\nm, text=cblue, anchor=south east] at (6.4,4.92) {$z$: finding embedding};
\node[font=\fontsize{4.9}{4.9}\selectfont, text=ink2, anchor=north] at (5.74,3.68)
     {\textcolor{cblue}{$\bullet$}Mass\ \textcolor{caqua}{$\bullet$}Calc.\ \textcolor{cmag}{$\bullet$}Dist.};
% s: standardised suspicion axis of the test lesions, rows BI-RADS 3/4/5
\begin{scope}[shift={(5.74,2.98)}, x=0.6cm, y=0.17cm]
  \fill[white, rounded corners=1.5pt] (-1.12,-1.6) rectangle (1.12,1.6);
  \draw[corange, rounded corners=1.5pt, line width=0.5pt] (-1.12,-1.6) rectangle (1.12,1.6);
  @@SDOTS@@
  \foreach \y/\l in {-1/3, 0/4, 1/5} \node[font=\fontsize{5}{5}\selectfont, text=ink2] at (-0.9,\y) {B\l};
\end{scope}
\node[font=\nm, text=corange, anchor=north east] at (6.39,2.66) {$s$: suspicion axis};
\draw[arr] (enc.east) -- ++(0.2,0) |- (5.12,4.3);
\draw[arr] (enc.east) ++(0.2,0) |- (5.04,2.98);

% ---------------- (a) objective and recipes
\node[blk, anchor=south west, minimum width=6.1cm, minimum height=1.22cm] (obj) at (0.18,0.98) {};
\node[anchor=north west, font=\sm\bfseries, text=ink] at ($(obj.north west)+(0.06,-0.04)$) {Loss};
\node[anchor=west, font=\sm, align=left] at ($(obj.west)+(0.08,-0.12)$)
     {$L_{find}$: findings from $z$\\[1.5pt] $L_{CL}$: BI-RADS order of $s$};
\node[anchor=west, font=\sm, align=left] at ($(obj.west)+(2.55,0)$)
     {$L_{steer}$: $\mathrm{sim}_w$ matched to $R_w$ (KL)\\[1.5pt]
      {\color{ink2}$R_w=w\,\mathrm{Jac}(Y)+(1-w)\,k_\sigma(B)$}\\[1.5pt]
      {\color{ink2}$w\sim U(0,1)$ drawn per anchor}};
\node[blk, anchor=south west, minimum width=2.98cm, minimum height=0.68cm, font=\sm] (kd) at (0.18,0.16)
     {label-free teacher: 9 frozen\\encoders $\rightarrow$ $L_{KD}$ on $z$};
\node[blk, anchor=south west, minimum width=2.98cm, minimum height=0.68cm, font=\sm] (soup) at (3.3,0.16)
     {soup: $K$ runs averaged\\in weight space $\rightarrow$ one model};

% ---------------- (b) dial and similarity
\begin{scope}[shift={(7.9,4.12)}]
  \foreach \i in {0,...,35} {
    \pgfmathsetmacro{\a}{180-\i*5}
    \pgfmathtruncatemacro{\c}{100-\i*100/35}
    \draw[line width=3.4pt, color=cblue!\c!corange] (\a:0.74) arc[start angle=\a, end angle=\a-5.4, radius=0.74];
  }
  \draw[ink, line width=0.9pt, -{Stealth[length=3.2pt,width=2.8pt]}] (0,0) -- (@@ANG@@:0.62);
  \fill[ink] (0,0) circle (1.4pt);
  \node[font=\sm, text=cblue, anchor=north, align=center] at (-0.74,-0.08) {$w{=}1$\\finding};
  \node[font=\sm, text=corange, anchor=north, align=center] at (0.74,-0.08) {$w{=}0$\\suspicion};
  \node[font=\sm\bfseries, text=ink, anchor=south west, inner sep=1pt] at (@@ANG@@:0.8) {$w{=}@@WLO@@$};
\end{scope}
\node[font=\nm, anchor=west] at (9.08,4.62) {$\mathrm{sim}_w=w\cos(z_q,z_g)$};
\node[font=\nm, anchor=west] at (9.5,4.2) {${}+(1-w)\,k_\rho(s_q,s_g)$};
\node[font=\sm, text=ink2, anchor=west, align=left] at (9.08,3.66) {gallery $(z_g,s_g)$ embedded once;\\ranked by $\mathrm{sim}_w$ for any $w$};

% ---------------- (b) one VinDr-Mammo test query and its neighbours
\begin{scope}[shift={(7.22,2.92)}]
@@ROW1@@
\end{scope}
\begin{scope}[shift={(7.22,1.6)}]
@@ROW2@@
\end{scope}
\node[font=\nm, rotate=90, anchor=south] at (7.17,2.46) {$w{=}1$};
\node[font=\nm, rotate=90, anchor=south] at (7.17,1.14) {$w{=}@@WLO@@$};
\node[font=\sm\bfseries, anchor=south] at (t00.north) {query};
\node[font=\sm, text=ink2, anchor=south] at ($(t02.north)!0.5!(t03.north)$) {top-4 neighbours};
\node[font=\fontsize{5.2}{6}\selectfont, text=ink2, anchor=north west, align=left] at (7.22,0.6)
     {\tikz\node[badge, fill=corange]{B5}; same BI-RADS as the query\quad
      \tikz\node[badge, fill=cbadge]{B4}; other BI-RADS};
\end{tikzpicture}
\end{document}
"""

if __name__ == "__main__":
    main()
