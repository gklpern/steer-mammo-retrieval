"""Model soup of single-model runs that share one initialisation (Wortsman et al. 2022), evaluated like train_ft.py.

Ingredients: runs trained with the same --init-seed (and S3-STEER seed 42, whose initialisation is identical, checked
2026-10-01). Soups (all are ONE model with the cost of one model at inference):
  uniform-merge  average of the merged LoRA updates dW = B A * scale per layer (added to the frozen weight) and of the
                 head parameters
  uniform-param  average of every trainable tensor (A and B separately; an approximation, reported for comparison)
  greedy-merge   ingredients added in order of their val J, kept only if the soup's val J does not drop
Reference: the embedding ensemble of the ingredients (mean cosine of z, mean s) = an upper bound that costs k models.
Reports val / test / CMMD J at w = 1 and w = .5, MAD@5, and paired bootstraps against the mean single ingredient.

  python soup_eval.py S3-STEER/seed42 S7-SOUP-I42/seed123 S7-SOUP-I42/seed2026 S7-SOUP-I42/seed7 S7-SOUP-I42/seed99
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent))
from ftlib import OUT_ROOT, Data, Encoder, LoRALinear, RetrievalNet, embed, retrieval_metrics, steer_sim  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
from task3 import paired_j  # noqa: E402

SPLITS = ("val", "test", "cmmd")


def build(a: dict, dev: torch.device) -> RetrievalNet:
    n_bir = (2 if a["birads_loss"] == "corn" else 3) if a["birads_w"] > 0 else 0
    return RetrievalNet(Encoder(a["enc"], a["rank"], a["alpha"], a["lora_drop"]), n_birads_out=n_bir, axis=a.get("axis", False)).to(dev)


def lora_names(net: RetrievalNet) -> list[str]:
    return [n for n, m in net.named_modules() if isinstance(m, LoRALinear)]


def make_soup(net: RetrievalNet, states: list[dict[str, torch.Tensor]], mode: str) -> RetrievalNet:
    """Load the averaged ingredients into net (in place). mode: merge | param."""
    avg = {k: torch.stack([s[k].float() for s in states]).mean(0) for k in states[0]}
    if mode == "param":
        net.load_state_dict(avg, strict=False)
        return net
    mods = dict(net.named_modules())
    head = {k: v for k, v in avg.items() if not any(k.startswith(n + ".") for n in lora_names(net))}
    net.load_state_dict(head, strict=False)
    for n in lora_names(net):
        m = mods[n]
        dw = torch.stack([(s[f"{n}.b"].float() @ s[f"{n}.a"].float()) * m.scale for s in states]).mean(0)
        with torch.no_grad():
            m.base.weight += dw.to(m.base.weight.device, m.base.weight.dtype)
            m.b.zero_()
    return net


def evaluate(net: RetrievalNet, data: Data, dev: torch.device) -> dict[str, dict]:
    out = {}
    rho = float(net.rho()) if net.axis is not None else 1.0
    for sp in SPLITS:
        e = embed(net, data.eval_u8[sp], dev)
        out[sp] = {"emb": e, "rho": rho}
    return out


def scores(embs: dict[str, dict], data: Data) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    res, per = {}, {}
    for sp in SPLITS:
        e = embs[sp]["emb"]
        for w in (1.0, 0.5):
            sim = None if "s" not in e or w == 1.0 else steer_sim(e["z"], e["s"].float(), w, embs[sp]["rho"])
            s, pq = retrieval_metrics(e["z"], data.metas[sp], sim=sim)
            res[f"{sp} w{w} J"], res[f"{sp} w{w} MAD5"] = s["J"], s["birads_mad5"]
            per[f"{sp} w{w}"] = pq["ap_at_10"]
    return res, per


def main() -> None:
    dev = torch.device("cuda")
    ingredients = [OUT_ROOT / x for x in sys.argv[1:]]
    metas_json = [json.loads((d / "metrics.json").read_text(encoding="utf-8")) for d in ingredients]
    a0 = metas_json[0]["args"]
    states = [torch.load(d / "trainable_best.pt", weights_only=False) for d in ingredients]
    val_j = [m["val"]["J"] for m in metas_json]
    data = Data(dev)
    rows: dict[str, dict[str, float]] = {}
    pers: dict[str, dict[str, np.ndarray]] = {}
    single_embs = []
    for st in states:  # each ingredient once: per-query arrays and embeddings for the ensemble
        net = build(a0, dev)
        net.load_state_dict(st, strict=False)
        single_embs.append(evaluate(net, data, dev))
        del net
        torch.cuda.empty_cache()
    singles = [scores(e, data) for e in single_embs]
    rows["single (mean)"] = {k: float(np.mean([r[k] for r, _ in singles])) for k in singles[0][0]}
    pers["single (mean)"] = {k: np.nanmean(np.stack([p[k] for _, p in singles]), 0) for k in singles[0][1]}
    for mode in ("merge", "param"):
        net = make_soup(build(a0, dev), states, mode)
        rows[f"uniform-{mode}"], pers[f"uniform-{mode}"] = scores(evaluate(net, data, dev), data)
        del net
    order = [int(i) for i in np.argsort(val_j)[::-1]]  # greedy soup (merge), by decreasing val J
    chosen = [order[0]]
    best = singles[order[0]]
    for i in order[1:]:
        net = make_soup(build(a0, dev), [states[j] for j in chosen + [i]], "merge")
        cand = scores(evaluate(net, data, dev), data)
        del net
        if cand[0]["val w1.0 J"] >= best[0]["val w1.0 J"]:
            chosen.append(i)
            best = cand
    rows["greedy-merge"], pers["greedy-merge"] = best
    ens = {}  # embedding ensemble (k models at inference): mean cosine of z, mean standardised s
    for sp in SPLITS:
        es = [e[sp] for e in single_embs]
        emb = {"z": F.normalize(torch.cat([e["emb"]["z"] for e in es], 1), dim=-1)}
        rho = 1.0
        if "s" in es[0]["emb"]:
            emb["s"] = torch.stack([(e["emb"]["s"] - e["emb"]["s"].mean()) / e["emb"]["s"].std() for e in es]).mean(0)
            rho = float(np.mean([e["rho"] / float(e["emb"]["s"].std()) for e in es]))
        ens[sp] = {"emb": emb, "rho": rho}
    rows["ensemble (k models)"], pers["ensemble (k models)"] = scores(ens, data)
    print(f"ingredients: {[str(d.relative_to(OUT_ROOT)) for d in ingredients]}; val J {np.round(val_j, 4).tolist()}; greedy keeps {chosen}")
    keys = list(rows["single (mean)"])
    print(f"{'system':22s} " + " ".join(f"{k:>16s}" for k in keys))
    for name, r in rows.items():
        print(f"{name:22s} " + " ".join(f"{r[k]:16.4f}" for k in keys))
    for name in ("uniform-merge", "uniform-param", "greedy-merge", "ensemble (k models)"):
        for k in ("test w1.0", "test w0.5", "cmmd w1.0", "cmmd w0.5"):
            sp = k.split()[0]
            dj = paired_j(pers["single (mean)"][k], pers[name][k], data.metas[sp])
            print(f"  {name} vs single (mean), {k}: dJ {dj['dJ']:+.4f} [{dj['dJ_ci'][0]:+.4f}, {dj['dJ_ci'][1]:+.4f}] p={dj['dJ_p']:.4f}")


if __name__ == "__main__":
    main()
