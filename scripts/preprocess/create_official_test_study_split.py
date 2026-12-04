from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    audit = ROOT / "results" / "dataset_audit" / "vindr_original_finding_audit"
    detector = ROOT / "results" / "detection" / "yolo26m_vindr_chinese"
    parser = argparse.ArgumentParser(description="Create one study-disjoint split shared by GT boxes and detector candidates.")
    parser.add_argument("--breast-metadata", type=Path, default=ROOT / "data" / "metadata" / "breast-level_annotations.csv")
    parser.add_argument("--legacy-split", type=Path, default=audit / "patient_split_v1.csv")
    parser.add_argument("--out-split", type=Path, default=audit / "study_split_official_test_v1.csv")
    parser.add_argument("--candidate-csv", type=Path, default=detector / "full_no_finding_conf045.csv",
                        help="optional: detector candidates on No-Finding images (not used by STEER); skipped if missing")
    parser.add_argument("--out-candidates", type=Path, default=detector / "full_no_finding_conf045_official_test_split.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    breast_rows = read_csv(args.breast_metadata)
    legacy = {row["patient_id"]: row for row in read_csv(args.legacy_split)}
    official_by_study: dict[str, str] = {}
    for row in breast_rows:
        study_id = row["study_id"]
        official = row["split"].strip().lower()
        previous = official_by_study.setdefault(study_id, official)
        if previous != official:
            raise ValueError(f"Study {study_id} occurs in multiple official splits")

    split_rows: list[dict[str, object]] = []
    split_by_study: dict[str, str] = {}
    for study_id in sorted(official_by_study):
        official = official_by_study[study_id]
        old = legacy.get(study_id, {})
        split = "test" if official == "test" else "val" if old.get("split") == "val" else "train"
        split_by_study[study_id] = split
        split_rows.append({
            "patient_id": study_id,
            "study_id": study_id,
            "split": split,
            "official_split": official,
            "legacy_split": old.get("split", ""),
            "primary_stratum": old.get("primary_stratum", ""),
        })

    rewritten: list[dict[str, object]] = []
    if not args.candidate_csv.exists():
        print(f"no detector candidates at {args.candidate_csv}; splitting the annotated studies only", flush=True)
    for row in (read_csv(args.candidate_csv) if args.candidate_csv.exists() else []):
        study_id = row.get("study_id") or row.get("patient_id") or ""
        if study_id not in split_by_study:
            raise ValueError(f"Candidate row has unknown study: {study_id}")
        item: dict[str, object] = dict(row)
        item["original_candidate_split"] = row.get("split", "")
        item["split"] = split_by_study[study_id]
        rewritten.append(item)

    sets = {name: {study for study, split in split_by_study.items() if split == name} for name in ("train", "val", "test")}
    overlaps = {
        "train_val": len(sets["train"] & sets["val"]),
        "train_test": len(sets["train"] & sets["test"]),
        "val_test": len(sets["val"] & sets["test"]),
    }
    if any(overlaps.values()):
        raise AssertionError(f"Study leakage remains: {overlaps}")
    if any(official_by_study[s] == "test" for s in sets["train"] | sets["val"]):
        raise AssertionError("Official test study leaked into development splits")

    write_csv(args.out_split, split_rows)
    if rewritten:
        write_csv(args.out_candidates, rewritten)
    summary = {
        "study_counts": dict(Counter(split_by_study.values())),
        "candidate_counts": dict(Counter(str(row["split"]) for row in rewritten)),
        "study_overlap": overlaps,
        "official_test_preserved": len(sets["test"]),
        "out_split": str(args.out_split),
        "out_candidates": str(args.out_candidates),
    }
    args.out_split.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
