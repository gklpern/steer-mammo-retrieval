"""Timing for the paper's efficiency claim: re-ranking a large gallery with a new w (STEER) versus re-embedding it (YOTO).

    .venv\\Scripts\\python.exe scripts\\research\\single\\timing_steer.py

(1) STEER: a synthetic gallery of N lesions (z: 384-d, unit norm; s: scalar). For a query, the cosine and the axis
    kernel are computed once; each new w recombines them and takes the top 10. Timed on CPU (numpy, float32).
(2) Re-embedding: forward passes of the trained encoder (DINOv2-B + LoRA, 224 px crops, batch 64, fp16 autocast) on
    the GPU; throughput in crops per second, extrapolated to N.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (HERE, HERE.parent, ROOT / "scripts" / "eval", ROOT / "scripts" / "train"):
    sys.path.append(str(p))
from ftlib import OUT_ROOT  # noqa: E402
from soup_eval import build  # noqa: E402

N = 1_000_000
rng = np.random.default_rng(0)
z = rng.standard_normal((N, 384), dtype=np.float32)
z /= np.linalg.norm(z, axis=1, keepdims=True)
s = rng.standard_normal(N).astype(np.float32)
q, sq, rho = z[0].copy(), float(s[0]), 1.37

t0 = time.perf_counter()
cos = z @ q
ker = np.exp(-((s - sq) ** 2) / (2 * rho * rho))
first = time.perf_counter() - t0
times = []
for w in np.linspace(1, 0, 11):
    t0 = time.perf_counter()
    sim = w * cos + (1 - w) * ker
    top = np.argpartition(-sim, 10)[:10]
    top = top[np.argsort(-sim[top])]
    times.append(time.perf_counter() - t0)
rerank = float(np.median(times))
print(f"STEER, N={N}: first query {first * 1e3:.1f} ms, each new w {rerank * 1e3:.1f} ms (median of 11)")

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
a0 = json.loads((OUT_ROOT / "S3-STEER" / "seed42" / "metrics.json").read_text(encoding="utf-8"))["args"]
net = build(a0, dev).eval()
x = torch.randn(64, 3, 224, 224, device=dev)
with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
    for _ in range(3):
        net(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    reps = 20
    for _ in range(reps):
        net(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
ips = reps * 64 / dt
print(f"Re-embedding on {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'}: {ips:.0f} crops/s, "
      f"N={N} -> {N / ips / 60:.1f} min per new w")
