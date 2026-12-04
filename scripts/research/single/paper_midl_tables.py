"""Table rows of the MIDL paper in its layout (after `paper_v4_export.py tables`).

  python scripts/research/single/paper_midl_tables.py

Reads the generated rows paper/midl2027/steer/tables/*_rows.tex and writes the rows that main.tex holds inline:
  *_short / paired_main / diag_r / neg_paired rows  row subsets of the exported tables (main-text versions);
  *_v3_rows.tex  citations dropped from names, SD next to the mean, Table 3 without the columns of Table 2,
                 Table 5 in two labelled blocks, thousands separators;
  *_v4_rows.tex  compact copies for the class font size: leading zeros dropped (0.783 -> .783), SD of J moved to
                 the caption, short row labels.
Numbers are never changed, only their presentation.
"""
import re
from pathlib import Path

D = Path(__file__).resolve().parents[3] / "paper" / "midl2027" / "steer" / "tables"
BS = "\\"
def rows(name):
    out = []
    for line in (D / name).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith(BS + "midrule"):
            out.append(None)
            continue
        if line.endswith(BS + BS):
            line = line[:-2].strip()
        out.append([c.strip() for c in line.split("&")])
    return out


def write(name, lines):
    text = "\n".join(lines) + "\n"
    text = text.replace("-0.000", "0.000")
    text = re.sub(r"(?<=[ &])-(?=\d)", "$-$", text)  # typographic minus in numeric cells
    (D / name).write_text(text, encoding="utf-8")
    print("wrote", name, len(lines))


def end(cells):
    return " & ".join(cells) + " " + BS + BS


# ---- Row subsets for the main text (taken verbatim from the exported tables).
def raw(name):
    return [ln.strip() for ln in (D / name).read_text(encoding="utf-8").splitlines() if ln.strip()]


def put(name, lines):
    (D / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", name, len(lines))


def short_name(line):
    for a, b in (("FT (findings) &", "Finding-only FT &"), ("FT + ", BS + "quad + "), ("STEER + KD &", "STEER + $L_{KL}$ &")):
        if line.startswith(a):
            return b + line[len(a):]
    return line


# Table 3 short: without the STEER + KD rows.
put("tab_full_short_rows.tex", [ln for ln in raw("tab_full_rows.tex") if not ln.startswith("STEER + KD &")])
# Paired tests of the main text.
MAIN_PAIRS = ("FT vs frozen", "STEER vs FT", "STEER vs BI-RADS head", "STEER vs YOTO", "STEER vs YOTO (last)",
              "Final$^" + BS + "ast$ vs committee")
put("tab_paired_main_rows.tex", [ln for ln in raw("tab_paired_rows.tex") if ln.split("&")[0].strip() in MAIN_PAIRS])
# Pearson r block of the diagnostic table.
diag = raw("tab_diag_rows.tex")
diag = diag[:next(i for i, ln in enumerate(diag) if ln.startswith(BS + "midrule"))]
put("tab_diag_r_rows.tex", [short_name(ln) for ln in diag if not ln.startswith(BS + "multicolumn")])
# Single-lesion CMMD table without its block header.
put("tab_single_short_rows.tex", [short_name(ln) for ln in raw("tab_single_rows.tex")
                                  if not ln.startswith(BS + "multicolumn")])
# Negative ablations as paired rows (VinDr dJ, p, CMMD dJ, p, dMAD; no column for the remaining tests).
neg = []
for ln in raw("tab_ablation_rows.tex"):
    if ln.endswith(BS + BS):
        ln = ln[:-2]
    c = [x.strip() for x in ln.split("&")]
    if len(c) < 9:
        continue
    name, vs, jt, djt, pt, jc, djc, pc, dmad = c[:9]
    neg.append(f"{name} vs {vs} & {djt} & {pt} & {djc} & {pc} & {dmad} & -- & -- & -- " + BS + BS)
put("tab_neg_paired_rows.tex", neg)


# ---- Table 2: comparison. Drop citations from names; SD on the same line.
names = {
    "Frozen DINOv2-B": "Frozen DINOv2-B",
    "FT (findings)": "FT (findings only)",
    "Committee (9 enc.)": "Committee (9 encoders)",
    "STEER (ours)": "STEER (ours)",
    "STEER-full (ours)": "STEER-full (ours)",
}
out = []
for r in rows("tab_compare_rows.tex"):
    if r is None:
        out.append(BS + "midrule")
        continue
    name = re.sub(r"~?" + re.escape(BS) + r"cite\{[^}]*\}", "", r[0]).strip()
    name = names.get(name, name)
    cells = [name]
    for c in r[1:]:
        m = re.fullmatch(re.escape(BS) + r"ms\{(.*)\}\{(.*)\}", c)
        if m:
            c = m.group(1) + BS + "sd{" + m.group(2) + "}"
        cells.append(c)
    out.append(end(cells))
write("tab_compare_v3_rows.tex", out)

# ---- Table 3: full metrics without the columns already in Table 2 (mAP, macro, MAD@5).
keep = [0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13]  # System R@1 R@5 R@10 P@5 P@10 mP@5 Mass Calc Dist BR@1 BR@5
out = []
for r in rows("tab_full_short_rows.tex"):
    if r is None:
        continue
    if len(r) == 1:  # group header \multicolumn{15}{l}{\emph{...}}
        title = re.search(re.escape(BS) + r"emph\{([^}]*)\}", r[0]).group(1)
        if out:
            out.append(BS + "midrule")
        out.append(BS + "multicolumn{12}{l}{" + BS + "textit{" + title + "}} " + BS + BS)
        continue
    name = r[0].replace("STEER + KD soup$^" + BS + "ast$", "STEER-full")
    cells = [name] + [r[i] for i in keep[1:]]
    out.append(end(cells))
write("tab_full_v3_rows.tex", out)

# ---- Table 5: paired differences, two labelled blocks, short labels.
short = {
    "FT vs frozen": "FT vs.\\ frozen encoder",
    "STEER vs FT": "STEER vs.\\ FT",
    "STEER vs BI-RADS head": "STEER vs.\\ BI-RADS head",
    "STEER vs YOTO": "STEER vs.\\ YOTO",
    "STEER vs YOTO (last)": "STEER vs.\\ YOTO (last epoch)",
    "Final$^\\ast$ vs committee": "STEER-full vs.\\ committee",
}
out = [BS + "multicolumn{9}{l}{" + BS + "textit{(a) Main comparisons}} " + BS + BS]
for r in rows("tab_paired_main_rows.tex"):
    if r is None:
        continue
    out.append(end([short.get(r[0], r[0])] + r[1:]))
out.append(BS + "midrule")
out.append(BS + "multicolumn{9}{l}{" + BS + "textit{(b) Variants that did not help, against STEER (distillation weight: against KD with weight 0.3)}} " + BS + BS)
for r in rows("tab_neg_paired_rows.tex"):
    if r is None:
        continue
    name = r[0].replace(" vs STEER", "").replace(" vs KD", "")
    name = name.replace("+ ", "+\\,").replace("weight EMA in one run", "weight EMA").replace("KD weight", "$L_{KL}$ weight")
    out.append(end([name] + r[1:6] + ["", "", ""]))
write("tab_paired_v3_rows.tex", out)

# ---- Table 1: thousands separator in the malignant column.
out = []
for r in rows("tab_data_rows.tex"):
    if r is None:
        continue
    if r[-1] == "1502":
        r[-1] = "1{,}502"
    out.append(end(r))
write("tab_data_v3_rows.tex", out)


# ---- v4: compact rows
LABELS = {
    r"\quad + graded ($w{=}0.7$)": r"\quad + graded",
    "Committee (9 enc.)": "Committee",
    "Frozen DINOv2-B": "Frozen encoder",
    r"STEER vs.\ YOTO (last epoch)": r"STEER vs.\ YOTO, last epoch",
    r"+\,focal-asymmetry lesions": r"+\,focal asymmetries",
}


def cells(line: str) -> str:
    if "&" not in line:
        return line
    head, *rest = line.split("&")
    for a, b in LABELS.items():
        head = head.replace(a, b)
    rest = [re.sub(r"(?<![\d.])0\.(\d)", r".\1", c) for c in rest]
    return "&".join([head] + rest)


for name in ("tab_compare", "tab_full", "tab_paired"):
    src = (D / f"{name}_v3_rows.tex").read_text(encoding="utf-8")
    src = re.sub(r"\\sd\{[0-9.]+\}", "", src)
    if name == "tab_paired":
        src = src.replace("Finding-only FT", "FT").replace("finding-only FT", "FT").replace("YOTO (last epoch)", "YOTO, last ep.")
    out = "\n".join(cells(x) for x in src.split("\n"))
    (D / f"{name}_v4_rows.tex").write_text(out, encoding="utf-8")
    print(name, "ok")
print((D / "tab_compare_v4_rows.tex").read_text(encoding="utf-8").split("\n")[0])


# ---- final row labels, as printed in the paper (Table 2: indented rows add one idea to finding-only fine-tuning)
FINAL = {
    "tab_compare": {"FT (findings only)": "Finding-only FT", "FT + SupCon": r"\quad + SupCon", "FT + graded": r"\quad + graded",
                    "FT + YOTO": r"\quad + YOTO", "FT + BI-RADS head": r"\quad + BI-RADS head", "Committee (9 encoders)": "Committee",
                    "STEER (ours)": "STEER", "STEER-full (ours)": "STEER-full"},
    "tab_full": {"FT": "Finding-only FT"},
    "tab_paired": {r"FT vs.\ frozen encoder": r"FT vs.\ frozen"},
}
for name, labels in FINAL.items():
    lines = (D / f"{name}_v4_rows.tex").read_text(encoding="utf-8").split("\n")
    for k, line in enumerate(lines):
        if "&" in line:
            head, rest = line.split("&", 1)
            lines[k] = labels.get(head.strip(), head.strip()) + " &" + rest
    text = "\n".join(lines).replace(" (distillation weight: against KD with weight 0.3)}}", "}}")
    (D / f"{name}_v4_rows.tex").write_text(text, encoding="utf-8")
print("final labels ok")
