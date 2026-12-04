"""EXP03 feature extraction: frozen backbone panel on the research image cache.

For each backbone, stores CLS and mean patch-token features for the requested arrays in
data/cache/research_2026_09/emb_frozen_{name}/{array}.pt.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

try:  # use the Windows certificate store (HTTPS-inspecting antivirus roots)
    import truststore

    truststore.inject_into_ssl()
except ImportError:  # pragma: no cover
    pass
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent))
from rcache import CACHE  # noqa: E402

TIMM = {
    "dinov2_s": "vit_small_patch14_dinov2.lvd142m",
    "dinov2_b": "vit_base_patch14_dinov2.lvd142m",
    "dinov2_l": "vit_large_patch14_dinov2.lvd142m",
    "dinov2_s_reg": "vit_small_patch14_reg4_dinov2.lvd142m",
    "dinov3_s": "vit_small_patch16_dinov3.lvd1689m",
    "dinov3_splus": "vit_small_plus_patch16_dinov3.lvd1689m",
    "dinov3_b": "vit_base_patch16_dinov3.lvd1689m",
    "dinov3_l": "vit_large_patch16_dinov3.lvd1689m",
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Backbone(torch.nn.Module):
    def __init__(self, name: str, size: int):
        super().__init__()
        self.name = name
        self.size = size
        if name in TIMM:
            import timm

            kwargs = {"img_size": size} if "dinov2" in name else {"dynamic_img_size": True}
            self.model = timm.create_model(TIMM[name], pretrained=True, num_classes=0, **kwargs)
            self.n_prefix = getattr(self.model, "num_prefix_tokens", 1)
            self.mean, self.std = MEAN, STD
        elif name == "rad_dino":
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained("microsoft/rad-dino")
            self.n_prefix = 1
            self.mean = torch.tensor([0.5307, 0.5307, 0.5307]).view(1, 3, 1, 1)
            self.std = torch.tensor([0.2583, 0.2583, 0.2583]).view(1, 3, 1, 1)
        else:
            raise ValueError(name)

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = next(self.model.parameters()).dtype
        x = ((x.float() - self.mean.to(x.device)) / self.std.to(x.device)).to(dtype)
        if self.name in TIMM:
            tokens = self.model.forward_features(x)
        else:
            tokens = self.model(pixel_values=x).last_hidden_state
        cls = tokens[:, 0]
        patch = tokens[:, self.n_prefix :].mean(1)
        return cls.float(), patch.float()


def run(name: str, arrays: list[str], size: int, batch: int, fp32: bool = False, cache: Path = CACHE) -> None:
    out_dir = cache / f"emb_frozen_{name}" if size == 224 else cache / f"emb_frozen_{name}_{size}"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [a for a in arrays if not (out_dir / f"{a}.pt").exists()]
    if not todo:
        return
    dev = torch.device("cuda")
    model = Backbone(name, size).to(dev).eval()
    if not fp32:
        model = model.half()
    for arr_name in todo:
        arr = np.load(cache / f"{arr_name}.npy", mmap_mode="r")
        grid = arr.ndim == 4
        flat = arr.reshape(-1, *arr.shape[-2:]) if grid else arr
        cls_all, patch_all = [], []
        for s in range(0, flat.shape[0], batch):
            x = torch.from_numpy(np.ascontiguousarray(flat[s : s + batch])).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
            if x.shape[-1] != size:
                x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
            c, p = model(x.to(dev))
            cls_all.append(c.cpu()); patch_all.append(p.cpu())
        cls, patch = torch.cat(cls_all), torch.cat(patch_all)
        if grid:
            cls, patch = cls.view(arr.shape[0], arr.shape[1], -1), patch.view(arr.shape[0], arr.shape[1], -1)
        torch.save({"embeddings": cls, "patchmean": patch}, out_dir / f"{arr_name}.pt")
        print(f"{name}@{size} {arr_name} {tuple(cls.shape)}", flush=True)
    del model
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(TIMM) + ["rad_dino"])
    parser.add_argument("--arrays", nargs="+", default=["tight_224", "global_224"])
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    for name in args.models:
        run(name, args.arrays, args.size, args.batch, args.fp32 or name == "dinov3_l", args.cache)


if __name__ == "__main__":
    main()
