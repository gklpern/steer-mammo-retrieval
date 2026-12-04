"""S5 evaluation: query-box refinement with the location head (VinDr test, EXP44 conditions).

For every condition (orig, exp1.25, exp1.5, shift), the query crop is cut from the condition's 2x window
(build_refine_windows.py) at the condition's box; a model with a loc head predicts the true box inside that crop, the
refined box is cut from the same window and embedded (optionally a second iteration). Gallery: the test lesions with
their original boxes (tight crops of the research cache, embeddings from eval.pt). Reports J (w = 1 and, with an
axis, w = .5), MAD@5 and the IoU of query / refined boxes with the true box. Models without a loc head give the
unrefined rows only.

  python box_refine_eval.py S5-LOC S5-WIDE S3-STEER
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import roi_align

sys.path.append(str(Path(__file__).resolve().parent))
from ftlib import OUT_ROOT, Encoder, RetrievalNet, retrieval_metrics  # noqa: E402
from losses import birads_expectation, box_from_param, giou  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
from rcache import CACHE  # noqa: E402
from task3 import Task3, paired_j  # noqa: E402

CONDS = ("orig", "exp1.25", "exp1.5", "shift")
SIZE = 640


def load(tag: str, seed: int, dev: torch.device) -> tuple[RetrievalNet, dict]:
    d = OUT_ROOT / tag / f"seed{seed}"
    a = json.loads((d / "metrics.json").read_text(encoding="utf-8"))["args"]
    n_bir = (2 if a["birads_loss"] == "corn" else 3) if a["birads_w"] > 0 else 0
    net = RetrievalNet(Encoder(a["enc"], a["rank"], a["alpha"], a["lora_drop"]), n_birads_out=n_bir, axis=a.get("axis", False),
                       loc=a.get("loc", False)).to(dev)
    net.load_state_dict(torch.load(d / "trainable_best.pt", weights_only=False), strict=False)
    return net.eval(), a


def to_window(meta: list[dict[str, str]], prefix: str) -> torch.Tensor:
    """Boxes (image pixels) -> window pixels of the 640 px condition window."""
    out = []
    for m in meta:
        cx1, cy1, cx2, cy2 = (float(m[k]) for k in ("crop_x1", "crop_y1", "crop_x2", "crop_y2"))
        sx, sy = SIZE / (cx2 - cx1), SIZE / (cy2 - cy1)
        x1, y1, x2, y2 = (float(m[f"{prefix}_{c}"]) for c in ("x1", "y1", "x2", "y2"))
        out.append([(x1 - cx1) * sx, (y1 - cy1) * sy, (x2 - cx1) * sx, (y2 - cy1) * sy])
    return torch.tensor(out)


def clamp_boxes(boxes: torch.Tensor) -> torch.Tensor:
    b = boxes.clone()
    b[:, 0::2] = b[:, 0::2].clamp(0, SIZE - 1)
    b[:, 1::2] = b[:, 1::2].clamp(0, SIZE - 1)
    b[:, 2] = torch.maximum(b[:, 2], b[:, 0] + 1)
    b[:, 3] = torch.maximum(b[:, 3], b[:, 1] + 1)
    return b


@torch.no_grad()
def crops(win: torch.Tensor, boxes: torch.Tensor, dev: torch.device, bs: int = 64) -> torch.Tensor:
    out = []
    for s in range(0, len(win), bs):
        w = win[s:s + bs].to(dev).float()[:, None] / 255.0
        b = clamp_boxes(boxes[s:s + bs]).to(dev)
        rois = torch.cat([torch.arange(len(b), device=dev, dtype=torch.float)[:, None], b], 1)
        out.append(roi_align(w, rois, output_size=224, spatial_scale=1.0, sampling_ratio=2, aligned=True).clamp(0, 1).cpu())
    return torch.cat(out)


@torch.no_grad()
def run(net: RetrievalNet, x: torch.Tensor, dev: torch.device, bs: int = 128) -> dict[str, torch.Tensor]:
    outs: dict[str, list[torch.Tensor]] = {}
    for s in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = net(x[s:s + bs].to(dev))
        for k, v in o.items():
            outs.setdefault(k, []).append(v.float().cpu())
    return {k: torch.cat(v) for k, v in outs.items()}


def iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    iw = (torch.minimum(a[:, 2], b[:, 2]) - torch.maximum(a[:, 0], b[:, 0])).clamp_min(0)
    ih = (torch.minimum(a[:, 3], b[:, 3]) - torch.maximum(a[:, 1], b[:, 1])).clamp_min(0)
    inter = iw * ih
    area = lambda z: (z[:, 2] - z[:, 0]).clamp_min(0) * (z[:, 3] - z[:, 1]).clamp_min(0)  # noqa: E731
    return inter / (area(a) + area(b) - inter).clamp_min(1e-6)


def main() -> None:
    dev = torch.device("cuda")
    metas = Task3().metas["test"]
    data = {}
    for c in CONDS:
        meta = list(csv.DictReader((CACHE / "ft" / f"refine_meta_{c}.csv").open(encoding="utf-8")))
        data[c] = (torch.from_numpy(np.load(CACHE / "ft" / f"refine_{c}_640.npy")), to_window(meta, "qbox"), to_window(meta, "box"))
    for tag in sys.argv[1:]:
        acc: dict[str, list[float]] = {}
        perq: dict[str, list[np.ndarray]] = {}
        for d in sorted(p for p in (OUT_ROOT / tag).glob("seed*") if (p / "eval.pt").exists()):
            net, a = load(tag, int(d.name[4:]), dev)
            g = torch.load(d / "eval.pt", weights_only=False)["test"]["emb"]
            rho = float(net.rho()) if net.axis is not None else 1.0

            def scores(q: dict[str, torch.Tensor], key: str) -> None:
                for w in ((1.0, 0.5) if "s" in g else (1.0,)):
                    sim = q["z"] @ g["z"].T
                    if w < 1:
                        sim = w * sim + (1 - w) * torch.exp(-(q["s"][:, None] - g["s"][None, :]) ** 2 / (2 * rho ** 2))
                    s, per = retrieval_metrics(g["z"], metas, sim=sim)
                    acc.setdefault(f"{key} w{w:.1f} J", []).append(s["J"])
                    perq.setdefault(f"{key} w{w:.1f}", []).append(per["ap_at_10"])
                    acc.setdefault(f"{key} w{w:.1f} MAD5", []).append(s["birads_mad5"])

            for c in CONDS:
                win, qbox, tbox = data[c]
                q = run(net, crops(win, qbox, dev), dev)
                scores(q, f"{c} query")
                acc.setdefault(f"{c} query IoU", []).append(float(iou(qbox, tbox).mean()))
                if c != "orig":
                    scores(run(net, crops(win, tbox, dev), dev), f"{c} oracle")
                if "loc" in q:
                    box = clamp_boxes(qbox)  # the crop the loc head actually saw
                    for it in (1, 2):
                        p = box_from_param(q["loc"])  # crop units -> window pixels
                        bw, bh = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
                        box = torch.stack([box[:, 0] + p[:, 0] * bw, box[:, 1] + p[:, 1] * bh, box[:, 0] + p[:, 2] * bw, box[:, 1] + p[:, 3] * bh], 1)
                        box = clamp_boxes(box)
                        q = run(net, crops(win, box, dev), dev)
                        scores(q, f"{c} refined{it}")
                        acc.setdefault(f"{c} refined{it} IoU", []).append(float(iou(box, tbox).mean()))
            del net
            torch.cuda.empty_cache()
        print(f"\n== {tag} (seed mean)", flush=True)
        for k, v in acc.items():
            print(f"  {k:28s} {np.mean(v):.4f}  (seeds {len(v)})", flush=True)
        pq = {k: np.nanmean(np.stack(v), 0) for k, v in perq.items()}
        for c in CONDS[1:]:
            for w in ("1.0", "0.5"):
                q, r = pq.get(f"{c} query w{w}"), pq.get(f"{c} refined1 w{w}")
                if q is not None and r is not None:
                    d = paired_j(q, r, metas)
                    print(f"  paired refined1 vs query, {c} w{w}: dJ {d['dJ']:+.4f} [{d['dJ_ci'][0]:+.4f}, {d['dJ_ci'][1]:+.4f}] p={d['dJ_p']:.4f}", flush=True)
        torch.save(pq, OUT_ROOT / tag / "box_refine_perquery.pt")


if __name__ == "__main__":
    main()
