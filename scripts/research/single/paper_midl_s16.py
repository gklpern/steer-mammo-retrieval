"""S16: sensitivity of STEER to the target bandwidth sigma and the temperature tau (pre-registered 2026-11-19).

  python paper_midl_s16.py

Each variant (3 seeds, plain embeddings) against S3-STEER: J at w = 1 on val/test/CMMD, CMMD MAD@5 at w = .5, and the
paired bootstrap of the seed-mean per-query values. H16a: |dJ| <= .01 on test and CMMD; H16b: |dMAD@5(w=.5)| <= .02 on CMMD.
Writes the "s16" block of results/research_2026_09/single/paper_v4/robustness_midl.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
import paper_v4_export as X  # noqa: E402
from ftlib import OUT_ROOT  # noqa: E402

OUT = OUT_ROOT / "paper_v4" / "robustness_midl.json"
VARIANTS = {"S16-SIG05": "sigma=0.5", "S16-SIG2": "sigma=2", "S16-TAU005": "tau=0.05", "S16-TAU02": "tau=0.2"}


def main() -> None:
    ctx = X.Ctx()
    ref_runs = X.runs_of_tag(ctx, "S3-STEER")
    ref1, ref5 = X.evaluate(ctx, ref_runs, w=1.0), X.evaluate(ctx, ref_runs, w=0.5)
    res = {"S3-STEER": {"n_runs": len(ref_runs), "w1": {sp: ref1[sp]["m"] for sp in ref1}, "w05": {sp: ref5[sp]["m"] for sp in ref5}}}
    for tag, desc in VARIANTS.items():
        rr = X.runs_of_tag(ctx, tag)
        if len(rr) < 3:
            print(f"{tag}: only {len(rr)} runs, skipped")
            continue
        e1, e5 = X.evaluate(ctx, rr, w=1.0), X.evaluate(ctx, rr, w=0.5)
        p1, p5 = X.compare(ctx, ref1, e1), X.compare(ctx, ref5, e5)
        h16a = all(abs(p1[sp]["dJ"]) <= 0.01 for sp in ("test", "cmmd"))
        h16b = abs(p5["cmmd"]["dMAD5"]) <= 0.02
        res[tag] = {"desc": desc, "n_runs": len(rr), "w1": {sp: e1[sp]["m"] for sp in e1}, "w05": {sp: e5[sp]["m"] for sp in e5},
                    "paired_w1": p1, "paired_w05": p5, "H16a": h16a, "H16b": h16b}
        print(f"{tag:11s} ({desc:9s}) test J {e1['test']['m']['J']:.3f} ({p1['test']['dJ']:+.3f}, p {p1['test']['dJ_p']:.3f})  "
              f"CMMD J {e1['cmmd']['m']['J']:.3f} ({p1['cmmd']['dJ']:+.3f}, p {p1['cmmd']['dJ_p']:.3f})  "
              f"CMMD MAD@5 w=.5 {e5['cmmd']['m']['MAD5']:.3f} ({p5['cmmd']['dMAD5']:+.3f})  H16a {h16a} H16b {h16b}")
    print(f"S3-STEER    test J {ref1['test']['m']['J']:.3f}  CMMD J {ref1['cmmd']['m']['J']:.3f}  CMMD MAD@5 w=.5 {ref5['cmmd']['m']['MAD5']:.3f}")
    R = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    R["s16"] = res
    OUT.write_text(json.dumps(R, indent=1, default=X._json), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
