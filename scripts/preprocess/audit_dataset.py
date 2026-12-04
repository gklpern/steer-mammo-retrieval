from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit VinDr-style lesion metadata.")
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)

    parser.add_argument("--patient-col", required=True)
    parser.add_argument("--image-col", required=True)
    parser.add_argument("--exam-col")
    parser.add_argument("--finding-col")
    parser.add_argument("--birads-col")
    parser.add_argument("--pathology-col")
    parser.add_argument("--view-col")
    parser.add_argument("--laterality-col")

    parser.add_argument("--bbox-format", choices=["xywh", "xyxy"], default="xywh")
    parser.add_argument("--x-col")
    parser.add_argument("--y-col")
    parser.add_argument("--w-col")
    parser.add_argument("--h-col")
    parser.add_argument("--x2-col")
    parser.add_argument("--y2-col")
    parser.add_argument("--image-width-col")
    parser.add_argument("--image-height-col")

    parser.add_argument("--normal-values", nargs="*", default=["normal", "Normal", "NORMAL"])
    return parser.parse_args()


def require_columns(df: pd.DataFrame, columns: list[str | None]) -> None:
    missing = [col for col in columns if col and col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def optional_series(df: pd.DataFrame, column: str | None, default: Any = pd.NA) -> pd.Series:
    if column and column in df.columns:
        return df[column]
    return pd.Series([default] * len(df), index=df.index)


def normalize_lesions(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    require_columns(
        df,
        [
            args.patient_col,
            args.image_col,
            args.exam_col,
            args.finding_col,
            args.birads_col,
            args.pathology_col,
            args.view_col,
            args.laterality_col,
            args.image_width_col,
            args.image_height_col,
        ],
    )

    bbox_columns = [args.x_col, args.y_col]
    if args.bbox_format == "xywh":
        bbox_columns += [args.w_col, args.h_col]
    else:
        bbox_columns += [args.x2_col, args.y2_col]
    require_columns(df, bbox_columns)

    lesions = pd.DataFrame(
        {
            "patient_id": df[args.patient_col],
            "image_id": df[args.image_col],
            "exam_id": optional_series(df, args.exam_col),
            "finding_category": optional_series(df, args.finding_col),
            "birads": optional_series(df, args.birads_col),
            "pathology": optional_series(df, args.pathology_col),
            "view": optional_series(df, args.view_col),
            "laterality": optional_series(df, args.laterality_col),
            "image_width": optional_series(df, args.image_width_col),
            "image_height": optional_series(df, args.image_height_col),
        }
    )

    if args.x_col and args.y_col:
        x1 = pd.to_numeric(df[args.x_col], errors="coerce")
        y1 = pd.to_numeric(df[args.y_col], errors="coerce")
        if args.bbox_format == "xywh":
            width = pd.to_numeric(df[args.w_col], errors="coerce")
            height = pd.to_numeric(df[args.h_col], errors="coerce")
            x2 = x1 + width
            y2 = y1 + height
        else:
            x2 = pd.to_numeric(df[args.x2_col], errors="coerce")
            y2 = pd.to_numeric(df[args.y2_col], errors="coerce")
            width = x2 - x1
            height = y2 - y1

        lesions["x_min"] = x1
        lesions["y_min"] = y1
        lesions["x_max"] = x2
        lesions["y_max"] = y2
        lesions["bbox_width"] = width
        lesions["bbox_height"] = height
        lesions["bbox_area"] = width * height
    else:
        lesions["x_min"] = np.nan
        lesions["y_min"] = np.nan
        lesions["x_max"] = np.nan
        lesions["y_max"] = np.nan
        lesions["bbox_width"] = np.nan
        lesions["bbox_height"] = np.nan
        lesions["bbox_area"] = np.nan

    lesions["image_width"] = pd.to_numeric(lesions["image_width"], errors="coerce")
    lesions["image_height"] = pd.to_numeric(lesions["image_height"], errors="coerce")
    image_area = lesions["image_width"] * lesions["image_height"]
    lesions["bbox_area_ratio"] = lesions["bbox_area"] / image_area.replace(0, np.nan)
    lesions["aspect_ratio"] = lesions["bbox_width"] / lesions["bbox_height"].replace(0, np.nan)
    lesions["distance_to_border"] = pd.concat(
        [
            lesions["x_min"],
            lesions["y_min"],
            lesions["image_width"] - lesions["x_max"],
            lesions["image_height"] - lesions["y_max"],
        ],
        axis=1,
    ).min(axis=1)
    lesions.insert(0, "lesion_id", [f"lesion_{i:07d}" for i in range(len(lesions))])
    return lesions


def build_summary(raw: pd.DataFrame, lesions: pd.DataFrame, args: argparse.Namespace) -> dict[str, Any]:
    finding = lesions["finding_category"].astype("string")
    is_normal = finding.isin(args.normal_values)
    bbox_rows = lesions["bbox_width"].notna() & lesions["bbox_height"].notna()
    image_bbox_counts = lesions.loc[bbox_rows].groupby("image_id", dropna=False).size()
    patient_exam_counts = lesions.groupby("patient_id", dropna=False)["exam_id"].nunique(dropna=True)

    summary: dict[str, Any] = {
        "source_rows": int(len(raw)),
        "patient_count": int(lesions["patient_id"].nunique(dropna=True)),
        "exam_count": int(lesions["exam_id"].nunique(dropna=True)),
        "image_count": int(lesions["image_id"].nunique(dropna=True)),
        "annotated_image_count": int(lesions.loc[bbox_rows, "image_id"].nunique(dropna=True)),
        "bbox_count": int(bbox_rows.sum()),
        "lesion_patient_count": int(lesions.loc[~is_normal, "patient_id"].nunique(dropna=True)),
        "normal_image_count": int(lesions.loc[is_normal, "image_id"].nunique(dropna=True)),
        "multi_bbox_image_count": int((image_bbox_counts > 1).sum()),
        "multi_bbox_image_ratio": float((image_bbox_counts > 1).mean()) if len(image_bbox_counts) else None,
        "multi_exam_patient_count": int((patient_exam_counts > 1).sum()),
    }
    return summary


def value_counts_frame(lesions: pd.DataFrame) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for column in ["birads", "finding_category", "pathology", "view", "laterality"]:
        counts = lesions[column].fillna("<missing>").value_counts(dropna=False).reset_index()
        counts.columns = ["value", "count"]
        counts.insert(0, "distribution", column)
        parts.append(counts)

    combo_cols = [
        ["finding_category", "birads"],
        ["finding_category", "pathology"],
        ["finding_category", "birads", "pathology"],
    ]
    for columns in combo_cols:
        counts = lesions.groupby(columns, dropna=False).size().reset_index(name="count")
        counts.insert(0, "distribution", " x ".join(columns))
        counts["value"] = counts[columns].astype("string").fillna("<missing>").agg(" | ".join, axis=1)
        parts.append(counts[["distribution", "value", "count"]])

    return pd.concat(parts, ignore_index=True)


def bbox_statistics(lesions: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "bbox_width",
        "bbox_height",
        "bbox_area",
        "bbox_area_ratio",
        "aspect_ratio",
        "distance_to_border",
    ]
    rows = []
    groups = [("<all>", lesions)]
    groups.extend((str(name), group) for name, group in lesions.groupby("finding_category", dropna=False))

    for group_name, group in groups:
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            if values.empty:
                continue
            rows.append(
                {
                    "group": group_name,
                    "metric": metric,
                    "count": int(values.size),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=0)),
                    "min": float(values.min()),
                    "p05": float(values.quantile(0.05)),
                    "p25": float(values.quantile(0.25)),
                    "median": float(values.median()),
                    "p75": float(values.quantile(0.75)),
                    "p95": float(values.quantile(0.95)),
                    "max": float(values.max()),
                }
            )
    return pd.DataFrame(rows)


def invalid_bboxes(lesions: pd.DataFrame, normal_values: list[str]) -> pd.DataFrame:
    bbox_cols = ["x_min", "y_min", "x_max", "y_max", "bbox_width", "bbox_height"]
    is_normal = lesions["finding_category"].astype("string").isin(normal_values)
    has_any_bbox_value = lesions[bbox_cols].notna().any(axis=1)
    requires_bbox = ~is_normal

    invalid = requires_bbox & (
        lesions["x_min"].isna()
        | lesions["y_min"].isna()
        | lesions["x_max"].isna()
        | lesions["y_max"].isna()
    )
    invalid |= has_any_bbox_value & ((lesions["bbox_width"] <= 0) | (lesions["bbox_height"] <= 0))
    has_dims = lesions["image_width"].notna() & lesions["image_height"].notna()
    invalid |= has_any_bbox_value & has_dims & (
        (lesions["x_min"] < 0)
        | (lesions["y_min"] < 0)
        | (lesions["x_max"] > lesions["image_width"])
        | (lesions["y_max"] > lesions["image_height"])
    )
    return lesions.loc[invalid].copy()


def write_figures(lesions: pd.DataFrame, out_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    figure_dir = out_dir / "audit_figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    for column in ["finding_category", "birads", "pathology", "view", "laterality"]:
        counts = lesions[column].fillna("<missing>").astype(str).value_counts().head(30)
        if counts.empty:
            continue
        fig, ax = plt.subplots(figsize=(10, max(4, 0.3 * len(counts))))
        counts.sort_values().plot(kind="barh", ax=ax)
        ax.set_title(column)
        ax.set_xlabel("count")
        fig.tight_layout()
        fig.savefig(figure_dir / f"{column}_distribution.png", dpi=160)
        plt.close(fig)

    values = lesions["bbox_area_ratio"].dropna()
    if not values.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(values.clip(upper=values.quantile(0.99)), bins=50)
        ax.set_title("bbox_area_ratio")
        ax.set_xlabel("area ratio, clipped at p99")
        ax.set_ylabel("count")
        fig.tight_layout()
        fig.savefig(figure_dir / "bbox_area_ratio_hist.png", dpi=160)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.metadata)
    lesions = normalize_lesions(raw, args)
    patients = lesions.groupby("patient_id", dropna=False).agg(
        image_count=("image_id", "nunique"),
        exam_count=("exam_id", "nunique"),
        lesion_count=("lesion_id", "count"),
        finding_categories=("finding_category", lambda x: "|".join(sorted(set(x.dropna().astype(str))))),
        birads_values=("birads", lambda x: "|".join(sorted(set(x.dropna().astype(str))))),
        pathology_values=("pathology", lambda x: "|".join(sorted(set(x.dropna().astype(str))))),
    ).reset_index()

    lesions.to_csv(args.out_dir / "lesions.csv", index=False)
    patients.to_csv(args.out_dir / "patients.csv", index=False)
    value_counts_frame(lesions).to_csv(args.out_dir / "class_distributions.csv", index=False)
    bbox_statistics(lesions).to_csv(args.out_dir / "bbox_statistics.csv", index=False)
    invalid_bboxes(lesions, args.normal_values).to_csv(args.out_dir / "invalid_bboxes.csv", index=False)

    bbox_rows = lesions["bbox_width"].notna() & lesions["bbox_height"].notna()
    multi_bbox = lesions.loc[bbox_rows].assign(
        bbox_count=lesions.loc[bbox_rows].groupby("image_id")["image_id"].transform("size")
    )
    multi_bbox.loc[multi_bbox["bbox_count"] > 1].to_csv(args.out_dir / "multi_bbox_images.csv", index=False)

    summary = build_summary(raw, lesions, args)
    with (args.out_dir / "dataset_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    write_figures(lesions, args.out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
