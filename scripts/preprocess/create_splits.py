from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create approximate stratified patient-level splits.")
    parser.add_argument("--lesions", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--patient-col", default="patient_id")
    parser.add_argument("--stratify-cols", nargs="+", default=["finding_category", "birads"])
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def patient_labels(df: pd.DataFrame, patient_col: str, stratify_cols: list[str]) -> pd.DataFrame:
    available = [col for col in stratify_cols if col in df.columns]
    if not available:
        raise ValueError("No stratification columns were found in the lesions table.")

    tmp = df[[patient_col] + available].copy()
    for col in available:
        tmp[col] = tmp[col].astype("string").fillna("<missing>")
    tmp["stratum"] = tmp[available].agg(" | ".join, axis=1)

    rows = []
    for patient_id, group in tmp.groupby(patient_col, dropna=False):
        counts = Counter(group["stratum"])
        primary = counts.most_common(1)[0][0]
        rows.append(
            {
                "patient_id": patient_id,
                "primary_stratum": primary,
                "lesion_count": int(len(group)),
                "strata": dict(counts),
            }
        )
    return pd.DataFrame(rows)


def make_split(patients: pd.DataFrame, ratios: dict[str, float], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    assignments = []

    for _, group in patients.groupby("primary_stratum", dropna=False):
        indices = group.index.to_numpy().copy()
        rng.shuffle(indices)
        n = len(indices)
        if n == 1:
            split_counts = {"train": 1, "val": 0, "test": 0}
        elif n == 2:
            split_counts = {"train": 1, "val": 0, "test": 1}
        else:
            split_counts = {split: int(np.floor(ratio * n)) for split, ratio in ratios.items()}
            remainder = n - sum(split_counts.values())
            fractional = sorted(
                ((ratios[split] * n - split_counts[split], split) for split in ratios),
                reverse=True,
            )
            for _, split in fractional[:remainder]:
                split_counts[split] += 1
            for split in ["train", "val", "test"]:
                if split_counts[split] == 0 and n >= 3:
                    donor = max(split_counts, key=split_counts.get)
                    if split_counts[donor] > 1:
                        split_counts[donor] -= 1
                        split_counts[split] += 1

        start = 0
        for split in ["train", "val", "test"]:
            stop = start + split_counts[split]
            for idx in indices[start:stop]:
                assignments.append({"patient_id": patients.loc[idx, "patient_id"], "split": split})
            start = stop

    return pd.DataFrame(assignments)


def main() -> None:
    args = parse_args()
    total = args.train_ratio + args.val_ratio + args.test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    df = pd.read_csv(args.lesions)
    if args.patient_col not in df.columns:
        raise ValueError(f"Missing patient column: {args.patient_col}")

    patients = patient_labels(df, args.patient_col, args.stratify_cols)
    assignments = make_split(
        patients,
        {"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio},
        args.seed,
    )
    out = patients.merge(assignments, on="patient_id", how="left")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out[["patient_id", "split", "primary_stratum", "lesion_count"]].to_csv(args.out, index=False)

    print(out["split"].value_counts().to_string())
    print("\nTop strata by split:")
    print(pd.crosstab(out["primary_stratum"], out["split"]).sort_index().head(30).to_string())


if __name__ == "__main__":
    main()
