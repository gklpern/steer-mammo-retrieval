"""Patient-level split of the external CMMD lesions into a development half and a confirmation half.

Pre-registered on 2026-09-29, after CCP had been tested on all of CMMD (EXP33) and before any new method was run:
methods designed for cross-dataset robustness are screened on CMMD-dev and confirmed once on CMMD-conf.
Patients are stratified by the set of findings they carry (mass / calcification / distortion combinations), seed
2027. Output: results/research_2026_09/task3/cmmd_split.csv (bbox_id, patient_id, finding, half).
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
from external_cmmd import CMMD  # noqa: E402
from featlib import write_rows  # noqa: E402
from task3 import L3, OUT_ROOT  # noqa: E402

OUT = OUT_ROOT / "cmmd_split.csv"


def cmmd_halves() -> dict[str, np.ndarray]:
    """Boolean masks over the three-finding CMMD lesions (order of CMMD().metas filtered to L3)."""
    import csv
    rows = list(csv.DictReader(OUT.open(encoding="utf-8")))
    half = np.array([r["half"] for r in rows])
    return {"dev": half == "dev", "conf": half == "conf"}


def main() -> None:
    cm = CMMD()
    metas = [m for m in cm.metas if m["finding_categories"] in L3]
    by_patient: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(metas):
        by_patient[str(m["patient_id"])].append(i)
    strata: dict[tuple, list[str]] = defaultdict(list)
    for p, idx in by_patient.items():
        strata[tuple(sorted({metas[i]["finding_categories"] for i in idx}))].append(p)
    rng = np.random.default_rng(2027)
    half_of = {}
    for key in sorted(strata):
        ps = sorted(strata[key])
        rng.shuffle(ps)
        for n, p in enumerate(ps):
            half_of[p] = "dev" if n % 2 == 0 else "conf"
    rows = [{"bbox_id": m["bbox_id"], "patient_id": m["patient_id"], "finding": m["finding_categories"], "half": half_of[str(m["patient_id"])]}
            for m in metas]
    write_rows(OUT, rows)
    for h in ("dev", "conf"):
        sel = [r for r in rows if r["half"] == h]
        print(h, "lesions", len(sel), "patients", len({r["patient_id"] for r in sel}),
              {f: sum(r["finding"] == f for r in sel) for f in L3})


if __name__ == "__main__":
    main()
