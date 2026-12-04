"""Export a static, local-only retrieval demo (no extra packages; open with Python's built-in web server).

    .venv\\Scripts\\python.exe scripts\\research\\single\\demo_static_export.py
    .venv\\Scripts\\python.exe -m http.server 8765 --directory results\\research_2026_09\\single\\demo_static

Model: the final STEER + KD soup (S13), embeddings from paper_v4/emb/soup_S13.pt, flip TTA (plain and mirrored crop
averaged), no alpha-QE. Galleries: VinDr-Mammo test (358) and CMMD (1,702, with biopsy results). The page ranks with
Sim_w = w cos(z_q, z_g) + (1 - w) exp(-(s_q - s_g)^2 / 2 rho^2) and excludes lesions of the query's patient.

The output holds image crops of VinDr-Mammo (PhysioNet restricted licence) and CMMD: keep it local, never publish it.
Patient ids are replaced by integer groups.
"""
from __future__ import annotations

import base64
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))
sys.path.append(str(HERE.parent))
from ftlib import OUT_ROOT, birads_value  # noqa: E402

from external_cmmd import CMMD  # noqa: E402
from rcache import CACHE  # noqa: E402
from task3 import L3, Task3  # noqa: E402

OUT = OUT_ROOT / "demo_static"
SHORT = {"Mass": "Kitle", "Suspicious Calcification": "Kalsifikasyon", "Architectural Distortion": "Distorsiyon"}
THUMB = 192


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


def tta(d: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    z = d["plain"][split]["z"] + d["flip"][split]["z"]
    z = torch.nn.functional.normalize(z, dim=1)
    s = (d["plain"][split]["s"] + d["flip"][split]["s"]) / 2
    return z.numpy(), s.numpy()


def to_img(a: np.ndarray) -> Image.Image:
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[0] in (1, 3):
        a = a.transpose(1, 2, 0)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.dtype != np.uint8:
        lo, hi = float(a.min()), float(a.max())
        a = ((a - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)
    return Image.fromarray(a).convert("L").resize((THUMB, THUMB), Image.BICUBIC)


def main() -> None:
    emb = torch.load(OUT_ROOT / "paper_v4" / "emb" / "soup_S13.pt", weights_only=False)
    t = Task3()
    cm = CMMD()
    keep = [i for i, m in enumerate(cm.metas) if m["finding_categories"] in L3]
    sets = {
        "test": (t.metas["test"], np.load(CACHE / "tight_224.npy", mmap_mode="r")[t.idx["test"]]),
        "cmmd": ([cm.metas[i] for i in keep], cm.array("tight_224")[keep]),
    }
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "img").mkdir(parents=True)
    data: dict[str, object] = {"rho": float(emb["rho"]), "model": "STEER + KD soup (S13), flip TTA", "sets": {}}
    for name, (metas, imgs) in sets.items():
        z, s = tta(emb, name)
        assert len(metas) == len(z) == len(imgs), (name, len(metas), len(z), len(imgs))
        groups: dict[str, int] = {}
        items = []
        for i, m in enumerate(metas):
            to_img(imgs[i]).save(OUT / "img" / f"{name}_{i}.jpg", quality=88)
            finds = [SHORT[x] for x in str(m["finding_categories"]).split("|") if x in SHORT]
            b = birads_value(m.get("birads"))
            items.append({
                "f": finds,
                "b": int(b) if np.isfinite(b) else None,
                "p": groups.setdefault(str(m["patient_id"]), len(groups)),
                "path": {"Malignant": "Kötü huylu", "Benign": "İyi huylu"}.get(str(m.get("pathology", "")), None),
            })
        data["sets"][name] = {"items": items, "z": b64(z), "s": b64(s), "dim": int(z.shape[1])}
        print(name, len(items), "lesions,", len(groups), "patients")
    (OUT / "data.js").write_text("window.DEMO = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")
    shutil.copy(HERE / "demo_static" / "index.html", OUT / "index.html")
    shutil.copy(HERE / "demo_static" / "demo_ac.bat", OUT / "demo_ac.bat")
    print("written", OUT)


if __name__ == "__main__":
    main()
