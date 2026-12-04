"""Fine-tune one encoder for lesion retrieval (single-model phase, 2026-09-29).

Loss = BCE(findings) + birads_w * L_BI-RADS + con_w * L_contrastive (see losses.py). Selection: VinDr val J after every
epoch (J = 0.5 * (mAP@10 + macro mAP@10)). The best trainable state (LoRA + heads) is evaluated on VinDr val/test and
CMMD (zero-shot), and embeddings plus per-query results are stored under results/research_2026_09/single/<tag>/.

Steerable model (--axis --con steer): z (finding embedding) plus a scalar suspicion axis s with a cumulative-link
BI-RADS loss; at query time sim_w = w * cos(z) + (1 - w) * exp(-ds^2 / 2 rho^2) for any w in [0, 1].
Every model with a suspicion readout (s, or the expected BI-RADS of a BI-RADS head) is also evaluated along w.
S15 baseline (--con yoto): loss-conditional training (YOTO): z(w) = l2(h * (1 + gamma(w)) + beta(w)) with a FiLM head on
the projection and the steer KL on cos(z(w)); selection and the w = 1 rows use z(1); the w grid re-embeds with z(w).

Example
  python train_ft.py --tag S0-FT-B --seed 42
  python train_ft.py --tag S0-FROZEN-B --rank 0 --seed 42
  python train_ft.py --tag S3-STEER-B --axis --axis-w 1 --con steer --con-w 1 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent))
import losses as L  # noqa: E402
from ftlib import (OUT_ROOT, Aug, Data, Encoder, RetrievalNet, auc, birads_value, embed, retrieval_metrics, spearman,  # noqa: E402
                   steer_sim, train_crops)

W_GRID = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0)

sys.path.append(str(Path(__file__).resolve().parents[1]))
from featlib import set_seed  # noqa: E402


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--enc", default="dinov2_b")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--lora-drop", type=float, default=0.1)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warmup", type=float, default=2.0)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--sampler", default="shuffle", choices=("shuffle", "balanced", "fold"))
    ap.add_argument("--find-w", type=float, default=1.0)
    ap.add_argument("--birads-w", type=float, default=0.0)
    ap.add_argument("--birads-loss", default="emd", choices=("emd", "corn", "ce"))
    ap.add_argument("--con", default="none", choices=("none", "supcon", "graded", "steer", "yoto"))
    ap.add_argument("--axis", action="store_true", help="scalar suspicion axis with a cumulative-link BI-RADS loss")
    ap.add_argument("--axis-w", type=float, default=1.0)
    ap.add_argument("--w-lo", type=float, default=0.0, help="steer: per-anchor trade-off w ~ U(w_lo, w_hi)")
    ap.add_argument("--w-hi", type=float, default=1.0)
    ap.add_argument("--uw", action="store_true", help="Kendall uncertainty weighting of the finding and BI-RADS losses")
    ap.add_argument("--con-w", type=float, default=0.0)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--target", default="softmax", choices=("softmax", "pow"), help="relevance target of the ranking KL")
    ap.add_argument("--rel-w", type=float, default=0.7, help="weight of the finding Jaccard in R")
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the trainable weights (0 = off)")
    ap.add_argument("--region", action="store_true", help="S4-lite: fuse frozen region nodes (region_nodes.py)")
    ap.add_argument("--win", default="window18_448", help="training window cache (build_ft_cache.py)")
    ap.add_argument("--aug-scale-max", type=float, default=1.3)
    ap.add_argument("--aug-shift", type=float, default=0.15)
    ap.add_argument("--loc", action="store_true", help="S5: regress the true box inside the jittered crop")
    ap.add_argument("--adv-w", type=float, default=0.0, help="Stage 5: GRL coefficient of the scanner discriminator (0 = off)")
    ap.add_argument("--init-seed", type=int, default=None, help="model-soup ingredients: seed of the model initialisation")
    ap.add_argument("--kd-w", type=float, default=0.0, help="S9: weight of the committee relational-distillation KL")
    ap.add_argument("--kd-tau", type=float, default=0.1)
    ap.add_argument("--kd-teacher", default="oof", choices=("oof", "raw"), help="S9: out-of-fold committee (fold-local) or raw W3 features (S9b)")
    ap.add_argument("--img-size", type=int, default=224, help="S10-HR: input resolution (224 or 448)")
    ap.add_argument("--fa-aux", action="store_true", help="S14: add focal-asymmetry-only train lesions as auxiliary items")
    ap.add_argument("--loc-w", type=float, default=1.0)
    ap.add_argument("--diff-w", type=float, default=0.0, help="weight of the difference-alignment term (needs --region)")
    ap.add_argument("--node-drop", type=float, default=0.2)
    ap.add_argument("--node-shuffle", action="store_true", help="control: nodes of another patient's lesion")
    ap.add_argument("--max-epochs-eval", type=int, default=0, help="debug: stop after this many epochs")
    ap.add_argument("--select", default="val", choices=("val", "last"),
                    help="kept state: best validation J at w = 1 (default) or the last epoch (selection check)")
    return ap.parse_args()


def lr_lambda(total: int, warm: int):
    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))
    return f


@torch.no_grad()
def zsel(net: RetrievalNet, e: dict[str, torch.Tensor], dev: torch.device, w: float = 1.0) -> torch.Tensor:
    """Retrieval embedding of an embed() output: z, or z(w) of the FiLM-conditioned S15 YOTO baseline."""
    if net.film is None:
        return e["z"]
    return net.condition(e["h"].to(dev), float(w)).cpu()


def main() -> None:
    a = parse()
    dev = torch.device("cuda")
    set_seed(a.seed)
    out = OUT_ROOT / a.tag / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    data = Data(dev, win_name=a.win, eval_size=a.img_size)
    if a.fa_aux:  # before the schedule: steps per epoch include the auxiliary items
        data.add_fa_aux(dev)
    n_bir = (2 if a.birads_loss == "corn" else 3) if a.birads_w > 0 else 0
    assert a.con != "steer" or a.axis, "--con steer needs --axis"
    if a.init_seed is not None:  # model-soup ingredients: shared initialisation, the run seed drives data and noise
        set_seed(a.init_seed)
    net = RetrievalNet(Encoder(a.enc, a.rank, a.alpha, a.lora_drop, grad_ckpt=a.grad_ckpt, img_size=a.img_size), n_birads_out=n_bir, axis=a.axis,
                       region=a.region, node_drop=a.node_drop, loc=a.loc, adv=a.adv_w > 0, film=a.con == "yoto").to(dev)
    if a.init_seed is not None:
        set_seed(a.seed)
    if a.kd_w > 0:
        data.load_teacher(dev) if a.kd_teacher == "oof" else data.load_teacher_raw(dev)
    if a.adv_w > 0:
        from ftlib import grad_reverse, scanner_of
        scanner = scanner_of([str(m["image_id"]) for m in data.task.metas["train"]]).to(dev)
        cnt = torch.bincount(scanner[scanner >= 0], minlength=4).float()
        adv_cw = (cnt.sum() / (4 * cnt.clamp_min(1))).to(dev)  # class-balanced CE weights
    if a.region:
        data.load_nodes(dev, shuffle_seed=a.seed + 7 if a.node_shuffle else None)
        train_pats = [str(m["patient_id"]) for m in data.task.metas["train"]]
    enc_p = [p for p in net.enc.parameters() if p.requires_grad]
    head_p = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("enc.")]
    groups = [{"params": head_p, "lr": a.head_lr, "weight_decay": 1e-4}]
    eta = None
    if a.uw:
        eta = torch.zeros(2, device=dev, requires_grad=True)  # log variances of the finding and BI-RADS losses
        groups.append({"params": [eta], "lr": a.head_lr, "weight_decay": 0.0})
    if enc_p:
        groups.append({"params": enc_p, "lr": a.lr, "weight_decay": a.wd})
    opt = torch.optim.AdamW(groups)
    spe = math.ceil(data.n / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(a.epochs * spe, int(a.warmup * spe)))
    pw = L.pos_weight(data.y)
    g = torch.Generator(device=dev).manual_seed(a.seed)
    gcpu = torch.Generator().manual_seed(a.seed)
    aug = Aug(on=not a.no_aug, scale=(0.85, a.aug_scale_max), shift=a.aug_shift)
    trainable = {n for n, p in net.named_parameters() if p.requires_grad}
    print(f"[{a.tag} s{a.seed}] trainable {sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6:.2f}M, "
          f"steps/epoch {spe}", flush=True)
    best, best_ep, best_state, hist = -1.0, 0, None, []
    params = {n: p for n, p in net.named_parameters() if n in trainable}
    ema = {n: p.detach().clone() for n, p in params.items()} if a.ema > 0 else None
    for ep in range(1, a.epochs + 1):
        net.train()
        t0 = time.time()
        if a.sampler == "balanced":
            w = (data.y / data.y.sum(0).clamp_min(1)).sum(1).cpu()
            perm = torch.multinomial(w, data.n, replacement=True, generator=gcpu)
        elif a.sampler == "fold":  # every batch from one CV fold (S9: teacher similarities are fold-local)
            folds = torch.from_numpy(data.task.folds)
            chunks = []
            for k in torch.randperm(int(folds.max()) + 1, generator=gcpu).tolist():
                ix = torch.where(folds == k)[0]
                ix = ix[torch.randperm(len(ix), generator=gcpu)]
                chunks += [ix[i:i + a.bs] for i in range(0, len(ix), a.bs)]
            order = torch.randperm(len(chunks), generator=gcpu).tolist()
            perm = torch.cat([chunks[i] for i in order])
        else:
            perm = torch.randperm(data.n, generator=gcpu)
        run = {"loss": 0.0, "find": 0.0, "birads": 0.0, "con": 0.0}
        for s in range(0, data.n, a.bs):
            idx = perm[s:s + a.bs].to(dev)
            if len(idx) < 2:
                continue
            if a.loc:
                x, rois, flip = train_crops(data, idx, g, aug, return_rois=True, out_size=a.img_size)
            else:
                x = train_crops(data, idx, g, aug, out_size=a.img_size)
            nd = None
            if a.region:
                src = idx
                if a.node_shuffle:  # nodes of other patients' lesions, redrawn every batch
                    from ftlib import other_patient_perm
                    perm = other_patient_perm(train_pats, gcpu)
                    src = perm.to(dev)[idx]
                nd = tuple(data.nodes["train"][k][src] for k in ("bands", "glob", "mask"))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(x) if nd is None else net(x, nd)
            y, b = data.y[idx], data.birads[idx]
            lf = L.bce(o["find"], y, pw)
            run["find"] += lf.item()
            raw, weighted = [], []  # BI-RADS terms: head (EMD / CORN / CE) and cumulative link on the axis
            if n_bir:
                t = L.birads_loss(o["birads"], b, a.birads_loss)
                raw.append(t)
                weighted.append(a.birads_w * t)
            if a.axis:
                t = L.cumlink_nll(o["s"], b, net.thresholds())
                raw.append(t)
                weighted.append(a.axis_w * t)
            if raw:
                run["birads"] += sum(raw).item()
            if eta is not None and raw:
                loss = torch.exp(-eta[0]) * lf + eta[0] + torch.exp(-eta[1]) * sum(raw) + eta[1]
            else:
                loss = a.find_w * lf + sum(weighted)
            if a.con != "none" and a.con_w > 0:
                ok = L.allowed_pairs(idx, data.group)
                if a.con == "supcon":
                    lc = L.supcon(o["z"], y, ok, a.tau)
                elif a.con == "graded":
                    lc = L.graded_kl(o["z"], L.relevance(y, b, a.rel_w, a.sigma), ok, a.tau, a.gamma, a.target)
                elif a.con == "yoto":
                    w = a.w_lo + (a.w_hi - a.w_lo) * torch.rand(len(idx), device=dev, generator=g)
                    lc = L.yoto_kl(net.condition(o["h"], w), y, b, ok, w, a.tau, a.gamma, a.sigma, a.target)
                else:
                    w = a.w_lo + (a.w_hi - a.w_lo) * torch.rand(len(idx), device=dev, generator=g)
                    lc = L.steer_kl(o["z"], o["s"], net.rho(), data.y4[idx] if a.fa_aux else y, b, ok, w, a.tau, a.gamma, a.sigma, a.target)
                loss = loss + a.con_w * lc
                run["con"] += lc.item()
            if a.kd_w > 0:
                ok_kd = L.allowed_pairs(idx, data.group)
                if data.fold is not None:
                    ok_kd = ok_kd & (data.fold[idx][:, None] == data.fold[idx][None, :])
                tz = data.teacher[idx]
                lk = L.kl_rank(o["z"] @ o["z"].T, tz @ tz.T, ok_kd, a.kd_tau, 1.0, "softmax")
                loss = loss + a.kd_w * lk
                run["kd"] = run.get("kd", 0.0) + lk.item()
            if a.adv_w > 0:
                sc = scanner[idx]
                ok_s = sc >= 0
                if ok_s.any():
                    logit_s = net.adv(torch.cat([grad_reverse(o["z"], a.adv_w), y], 1))
                    la = torch.nn.functional.cross_entropy(logit_s[ok_s].float(), sc[ok_s], weight=adv_cw)
                    loss = loss + la
                    run["adv"] = run.get("adv", 0.0) + la.item()
            if a.loc:
                bx = data.box[idx]
                rw = (rois[:, 2] - rois[:, 0]).clamp_min(1.0)
                rh = (rois[:, 3] - rois[:, 1]).clamp_min(1.0)
                tb = torch.stack([(bx[:, 0] - rois[:, 0]) / rw, (bx[:, 1] - rois[:, 1]) / rh,
                                  (bx[:, 2] - rois[:, 0]) / rw, (bx[:, 3] - rois[:, 1]) / rh], 1)
                tb = torch.where(flip[:, None], torch.stack([1 - tb[:, 2], tb[:, 1], 1 - tb[:, 0], tb[:, 3]], 1), tb)
                ll = L.loc_loss(o["loc"], tb)
                loss = loss + a.loc_w * ll
                run["loc"] = run.get("loc", 0.0) + ll.item()
            if a.region and a.diff_w > 0:
                ld = L.diff_align(o["u"], o["z_t"], L.allowed_pairs(idx, data.group))
                loss = loss + a.diff_w * ld
                run["diff"] = run.get("diff", 0.0) + ld.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                with torch.no_grad():
                    for n, p in params.items():
                        ema[n].mul_(a.ema).add_(p.detach(), alpha=1 - a.ema)
            run["loss"] += loss.item()
        if ema is not None:  # evaluate (and keep) the EMA weights
            live = {n: p.detach().clone() for n, p in params.items()}
            net.load_state_dict(ema, strict=False)
        ev = embed(net, data.eval_u8["val"], dev, nodes=data.nodes["val"] if a.region else None)
        vs, _ = retrieval_metrics(zsel(net, ev, dev), data.metas["val"])
        row = {"epoch": ep, **{k: v / spe for k, v in run.items()}, "val_J": vs["J"], "val_map": vs["map_at_10"],
               "val_macro": vs["macro_map_at_10"], "val_mad5": vs["birads_mad5"], "sec": time.time() - t0}
        hist.append(row)
        if vs["J"] > best or a.select == "last":
            best, best_ep = vs["J"], ep
            best_state = {n: p.detach().cpu().clone() for n, p in net.named_parameters() if n in trainable}
        if ema is not None:
            net.load_state_dict(live, strict=False)
        print(f"  ep {ep:2d} loss {row['loss']:.4f} (f {row['find']:.3f} b {row['birads']:.3f} c {row['con']:.3f}) "
              f"val J {vs['J']:.4f} mAP {vs['map_at_10']:.4f} macro {vs['macro_map_at_10']:.4f} MAD5 {vs['birads_mad5']:.3f} "
              f"[{row['sec']:.0f}s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB]", flush=True)
        if a.max_epochs_eval and ep >= a.max_epochs_eval:
            break
    net.load_state_dict(best_state, strict=False)
    torch.save(best_state, out / "trainable_best.pt")
    res, store = {"args": vars(a), "best_epoch": best_ep}, {}
    if a.axis:
        res["rho"], res["thresholds"] = float(net.rho()), net.thresholds().tolist()
    for split in ("val", "test", "cmmd"):
        e = embed(net, data.eval_u8[split], dev, nodes=data.nodes[split] if a.region else None)
        metas = data.metas[split]
        zr = zsel(net, e, dev)
        s, per = retrieval_metrics(zr, metas)
        res[split] = s
        store[split] = {"emb": e, "per_query": per}
        if net.film is not None:  # S15 YOTO: the conditioned embedding of every grid w (the gallery is re-embedded per w)
            store[split]["zw"], store[split]["steer"], curve = {}, {}, []
            for w in W_GRID:
                zw = zsel(net, e, dev, w)
                sw, pw_ = retrieval_metrics(zw, metas)
                curve.append({"w": w, **{k: sw[k] for k in ("J", "map_at_10", "macro_map_at_10", "ap_Architectural Distortion",
                                                            "birads_top1", "birads_p5", "birads_mad5") + (("path_macro_p5",) if "path_macro_p5" in sw else ())}})
                store[split]["zw"][w], store[split]["steer"][w] = zw, pw_
            res[f"steer_{split}"] = curve
        # suspicion readout: the axis s, or the expected BI-RADS of the BI-RADS head (in BI-RADS units)
        susp, rho = None, a.sigma
        if "s" in e:
            susp, rho = e["s"], float(net.rho())
        elif "birads" in e:
            susp = L.birads_expectation(e["birads"], a.birads_loss)
        if susp is not None:
            bv = np.array([birads_value(m.get("birads")) for m in metas])
            s["susp_spearman"] = spearman(susp.numpy(), bv)
            if "pathology" in metas[0]:
                s["susp_auc_malignant"] = auc(susp.numpy(), np.array([m["pathology"] == "Malignant" for m in metas]))
            curve, store[split]["steer"] = [], {}
            for w in W_GRID:
                sw, pw_ = retrieval_metrics(e["z"], metas, sim=steer_sim(e["z"], susp.float(), w, rho))
                curve.append({"w": w, **{k: sw[k] for k in ("J", "map_at_10", "macro_map_at_10", "ap_Architectural Distortion",
                                                            "birads_top1", "birads_p5", "birads_mad5") + (("path_macro_p5",) if "path_macro_p5" in sw else ())}})
                store[split]["steer"][w] = pw_
            res[f"steer_{split}"] = curve
        if split == "cmmd":
            for hn, mask in data.cmmd_halves.items():
                ix = np.where(mask)[0]
                res[f"cmmd_{hn}"], _ = retrieval_metrics(zr[ix], [metas[i] for i in ix])
    torch.save(store, out / "eval.pt")
    (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(hist[0]))
        wr.writeheader()
        wr.writerows(hist)
    summary = {"tag": a.tag, "seed": a.seed, "best_epoch": best_ep}
    for split in ("val", "test", "cmmd", "cmmd_dev", "cmmd_conf"):
        s = res[split]
        summary.update({f"{split}_J": s["J"], f"{split}_map": s["map_at_10"], f"{split}_macro": s["macro_map_at_10"],
                        f"{split}_AD": s["ap_Architectural Distortion"], f"{split}_bt1": s["birads_top1"], f"{split}_mad5": s["birads_mad5"]})
        if "path_macro_p5" in s:
            summary[f"{split}_path5"] = s["path_macro_p5"]
    runs = OUT_ROOT / ("runs_debug.csv" if a.max_epochs_eval else "runs.csv")
    new = not runs.exists()
    with runs.open("a", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary))
        if new:
            wr.writeheader()
        wr.writerow(summary)
    print("RESULT", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()}), flush=True)


if __name__ == "__main__":
    main()
