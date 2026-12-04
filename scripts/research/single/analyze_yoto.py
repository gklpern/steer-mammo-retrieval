"""S15 (YOTO baseline): the pre-registered H15 checks from paper_v4/numbers.json (written by paper_v4_export.py tables).

  python analyze_yoto.py [numbers.json]     # default: results/research_2026_09/single/paper_v4/numbers.json

H15a  STEER's front is not dominated by YOTO's: at matched MAD@5 (best J among the w-grid points with MAD@5 <= m), STEER's
      best J >= YOTO's - .005 on VinDr test and CMMD, at every threshold m that both reach.
H15b  at w = 1, STEER's J >= YOTO's J (paired, two-sided; a significant YOTO win rejects).
Also: does YOTO reach a lower MAD@5 than STEER, YOTO at w = .7 against GRADED (fixed w = .7), steering cost within YOTO.
Both YOTO versions are checked: "yoto" (best validation epoch, pre-registered) and "yoto_last" (last-epoch state, the
selection check logged before seeds 123 and 2026 finished).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from ftlib import OUT_ROOT  # noqa: E402

N = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else OUT_ROOT / "paper_v4" / "numbers.json").read_text(encoding="utf-8"))
C, F, P, S = N["curves"], N["front"], N["paired"], N["systems"]
SHOW = [k for k in ("steer", "kd", "yoto", "yoto_last", "axis", "emd") if k in C]
VERSIONS = [k for k in ("yoto", "yoto_last") if k in C]
NAN = float("nan")


def fmt(x: float | None) -> str:
    return "  -- " if x is None else f"{x:.3f}"


def row(r: dict, sp: str) -> str:
    out = f"dJ {r['dJ']:+.4f} (p {r['dJ_p']:.3f})  dMAD5 {r.get('dMAD5', NAN):+.4f} (p {r.get('dMAD5_p', NAN):.3f})"
    if sp == "cmmd" and "dkNN_AUC" in r:
        out += f"  dkNN {r['dkNN_AUC']:+.4f} (p {r['dkNN_AUC_p']:.3f})  dPath5 {r['dpath5']:+.4f} (p {r['dpath5_p']:.3f})"
    return out


for sp in ("test", "cmmd"):
    print(f"\n=== {sp}: J / MAD@5 along w (seed means)")
    print("w    " + "".join(f"{k:>16s}" for k in SHOW))
    for w in C["steer"][sp]:
        print(f"{w:4s} " + "".join(f"     {C[k][sp][w]['J']:.3f}/{C[k][sp][w]['MAD5']:.3f}" for k in SHOW))
    if sp == "cmmd":
        print("kNN-AUC along w\nw    " + "".join(f"{k:>11s}" for k in SHOW))
        for w in C["steer"][sp]:
            print(f"{w:4s} " + "".join(f"      {C[k][sp][w]['kNN_AUC']:.3f}" for k in SHOW))
    print("fronts (best J with MAD@5 <= m, w > 0):")
    for m in F["steer"][sp]:
        print(f"  m {m}: " + "  ".join(f"{k} {fmt(F[k][sp][m])}" for k in SHOW))
    print("  min MAD@5 over w > 0: " + "  ".join(
        f"{k} {min(p['MAD5'] for w, p in C[k][sp].items() if float(w) > 0):.3f}" for k in SHOW))

for v in VERSIONS:
    print(f"\n=== H15a ({v}): STEER best J - YOTO best J at matched MAD@5 (need >= -.005 where both reach m)")
    ok_a = True
    for sp in ("test", "cmmd"):
        for m in F["steer"][sp]:
            a, b = F["steer"][sp][m], F[v][sp][m]
            if a is None or b is None:
                print(f"  {sp} m {m}: STEER {fmt(a)} YOTO {fmt(b)} (not both reached)")
                continue
            d = a - b
            ok_a &= d >= -0.005
            print(f"  {sp} m {m}: {d:+.3f} {'ok' if d >= -0.005 else 'FAIL'}")
    print(f"  H15a ({v}):", "supported" if ok_a else "rejected")
    key = f"steer_vs_{v}"
    print(f"=== H15b ({v}): STEER vs YOTO at w = 1 (paired)")
    for sp in ("test", "cmmd"):
        print(f"  {sp}: " + row(P[key][sp], sp))
    rej = any(P[key][sp]["dJ"] < 0 and P[key][sp]["dJ_p"] < 0.05 for sp in ("test", "cmmd"))
    print(f"  H15b ({v}):", "rejected (significant YOTO win)" if rej else "supported (no significant YOTO win)")

print("\n=== other comparisons")
for k in ("yoto_vs_graded", "kd_vs_yoto", "yoto_w05_vs_w1", "yoto_w07_vs_graded", "steer_w05_vs_yoto_w05",
          "kd_vs_yoto_last", "yotolast_vs_yoto", "yotolast_w05_vs_w1", "steer_w05_vs_yotolast_w05"):
    if k in P:
        for sp in ("test", "cmmd"):
            print(f"  {k:26s} {sp}: " + row(P[k][sp], sp))
for k in ("ft", "graded", "yoto", "yoto_last", "steer", "kd"):
    if k in S:
        t, c = S[k]["test"], S[k]["cmmd"]
        print(f"  {k:9s} test J {t['J']:.3f}+-{t.get('J_sd', NAN):.3f} MAD5 {t['MAD5']:.3f} | cmmd J {c['J']:.3f}+-{c.get('J_sd', NAN):.3f} "
              f"MAD5 {c['MAD5']:.3f} path5 {c['path5']:.3f} kNN {c['kNN_AUC']:.3f}")
for v in VERSIONS:
    print(f"  {v} vs FT (J):", {sp: (round(N["vs_ft"][v][sp]["dJ"], 4), round(N["vs_ft"][v][sp]["dJ_p"], 4)) for sp in ("test", "cmmd")})
