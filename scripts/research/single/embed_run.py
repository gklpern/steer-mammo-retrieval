"""Re-embed a trained single-model run on all splits (train/val/test tight crops of VinDr, CMMD) for re-ranking and
other post-hoc analyses.

  python embed_run.py S3-STEER 42      ->  results/research_2026_09/single/S3-STEER/seed42/emb_all.pt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from ftlib import OUT_ROOT, Encoder, RetrievalNet, embed  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
from external_cmmd import CMMD  # noqa: E402
from rcache import CACHE  # noqa: E402
from task3 import L3, Task3  # noqa: E402


def load_net(tag: str, seed: int, dev: torch.device) -> tuple[RetrievalNet, dict]:
    d = OUT_ROOT / tag / f"seed{seed}"
    a = json.loads((d / "metrics.json").read_text(encoding="utf-8"))["args"]
    n_bir = (2 if a["birads_loss"] == "corn" else 3) if a["birads_w"] > 0 else 0
    net = RetrievalNet(Encoder(a["enc"], a["rank"], a["alpha"], a["lora_drop"]), n_birads_out=n_bir, axis=a.get("axis", False)).to(dev)
    state = torch.load(d / "trainable_best.pt", weights_only=False)
    missing = set(state) - {n for n, _ in net.named_parameters()}
    assert not missing, missing
    net.load_state_dict(state, strict=False)
    return net.eval(), a


def main() -> None:
    tag, seed = sys.argv[1], int(sys.argv[2])
    dev = torch.device("cuda")
    net, a = load_net(tag, seed, dev)
    t = Task3()
    tight = np.load(CACHE / "tight_224.npy", mmap_mode="r")
    cm = CMMD()
    keep = [i for i, m in enumerate(cm.metas) if m["finding_categories"] in L3]
    arrays = {s: np.asarray(tight[t.idx[s]]) for s in ("train", "val", "test")}
    arrays["cmmd"] = cm.array("tight_224")[keep]
    out = {s: embed(net, u8, dev) for s, u8 in arrays.items()}
    if a.get("axis"):
        out["rho"] = float(net.rho())
        out["thresholds"] = net.thresholds().detach().cpu()
    torch.save(out, OUT_ROOT / tag / f"seed{seed}" / "emb_all.pt")
    print("saved", tag, seed, {s: tuple(v["z"].shape) for s, v in out.items() if isinstance(v, dict)})


if __name__ == "__main__":
    main()
