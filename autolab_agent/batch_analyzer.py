from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .trajectory_metrics import LogValidationError, compute_metrics


SUMMARY_COLUMNS = [
    "log_file",
    "experiment_id",
    "experiment_name",
    "algorithm",
    "trajectory_type",
    "load_kg",
    "sample_count",
    "duration_s",
    "rmse_x",
    "rmse_y",
    "rmse_z",
    "e_rms",
    "e_avg",
    "max_error",
    "max_error_time",
    "metric_warnings",
]

REPORT_COLUMN_MAP = {
    "experiment_id": "Experiment",
    "algorithm": "Algorithm",
    "trajectory_type": "Trajectory",
    "load_kg": "Load (kg)",
    "rmse_x": "RMSE X (mm)",
    "rmse_y": "RMSE Y (mm)",
    "rmse_z": "RMSE Z (mm)",
    "e_rms": "Drive eRMS (mm)",
    "e_avg": "End-effector eAvg (mm)",
    "max_error": "Max Error (mm)",
    "max_error_time": "Max Error Time (s)",
    "metric_warnings": "Metric Warnings",
}

COMPACT_COLUMN_MAP = {
    "experiment_id": "Experiment",
    "algorithm": "Algorithm",
    "trajectory_type": "Trajectory",
    "load_kg": "Load (kg)",
    "e_avg": "End-effector eAvg (mm)",
    "max_error": "Max Error (mm)",
}


def analyze_log_file(csv_path: str | Path) -> dict[str, float | int | str]:
    """Analyze one trajectory log CSV and return summary metrics."""

    path = Path(csv_path)
    try:
        df = pd.read_csv(path)
        metrics = compute_metrics(df)
    except (LogValidationError, ValueError) as exc:
        raise LogValidationError(f"{path.name}: {exc}") from exc

    time_values = pd.to_numeric(df["time"], errors="raise")
    duration_s = float(time_values.max() - time_values.min())
    metadata = _extract_metadata(df, path)

    return {
        "log_file": path.name,
        "experiment_id": metadata["experiment_id"],
        "experiment_name": metadata["experiment_id"],
        "algorithm": metadata["algorithm"],
        "trajectory_type": metadata["trajectory_type"],
        "load_kg": metadata["load_kg"],
        "sample_count": int(len(df)),
        "duration_s": duration_s,
        "rmse_x": metrics.rmse_x,
        "rmse_y": metrics.rmse_y,
        "rmse_z": metrics.rmse_z,
        "e_rms": metrics.e_rms if metrics.e_rms is not None else "unavailable",
        "e_avg": metrics.e_avg,
        "max_error": metrics.max_error,
        "max_error_time": metrics.max_error_time,
        "metric_warnings": "; ".join(metrics.warnings),
    }


def analyze_log_directory(log_dir: str | Path) -> pd.DataFrame:
    """Analyze all CSV files in a directory with the standard log schema."""

    directory = Path(log_dir)
    csv_paths = sorted(directory.glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV experiment logs found in {directory}")

    rows = [analyze_log_file(path) for path in csv_paths]
    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    return sort_summary(summary)


def sort_summary(summary_df: pd.DataFrame) -> pd.DataFrame:
    return summary_df.sort_values(
        by=["trajectory_type", "load_kg", "algorithm", "experiment_id"],
        kind="stable",
    ).reset_index(drop=True)


def build_summary_table(summary_df: pd.DataFrame, compact: bool = False) -> str:
    """Return a report-friendly Markdown table with fixed column names."""

    column_map = COMPACT_COLUMN_MAP if compact else REPORT_COLUMN_MAP
    table = sort_summary(summary_df)[list(column_map)].rename(columns=column_map)
    return dataframe_to_markdown(table, numeric_decimals=3)


def build_algorithm_comparison(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Compare ADRC and CHADRC eAvg for matching trajectory/load groups."""

    rows: list[dict[str, float | str]] = []
    grouped = summary_df.groupby(["trajectory_type", "load_kg"], dropna=False)
    for (trajectory, load_kg), group in grouped:
        algorithms = {
            str(row["algorithm"]).upper(): float(row["e_avg"])
            for _, row in group.iterrows()
        }
        adrc = algorithms.get("ADRC")
        chadrc = algorithms.get("CHADRC")
        if adrc is None and chadrc is None:
            continue

        if adrc is not None and chadrc is not None:
            improvement = (adrc - chadrc) / adrc * 100 if adrc else 0.0
            better = "CHADRC" if chadrc < adrc else "ADRC"
        else:
            improvement = "N/A"
            better = "N/A"

        rows.append(
            {
                "Trajectory": trajectory,
                "Load (kg)": float(load_kg),
                "ADRC eAvg (mm)": adrc if adrc is not None else "N/A",
                "CHADRC eAvg (mm)": chadrc if chadrc is not None else "N/A",
                "Improvement (%)": improvement,
                "Better Algorithm": better,
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "Trajectory",
            "Load (kg)",
            "ADRC eAvg (mm)",
            "CHADRC eAvg (mm)",
            "Improvement (%)",
            "Better Algorithm",
        ],
    )


def build_algorithm_comparison_table(summary_df: pd.DataFrame) -> str:
    comparison = build_algorithm_comparison(summary_df)
    if comparison.empty:
        return "No matching ADRC / CHADRC experiment pairs found."
    return dataframe_to_markdown(comparison, numeric_decimals=3)


def build_batch_report(summary_df: pd.DataFrame, log_dir: str | Path) -> str:
    """Build a Markdown report for a batch analysis summary."""

    if summary_df.empty:
        raise ValueError("summary_df must not be empty")

    summary_df = sort_summary(summary_df)
    summary_table = build_summary_table(summary_df)
    comparison_df = build_algorithm_comparison(summary_df)
    comparison_table = (
        dataframe_to_markdown(comparison_df, numeric_decimals=3)
        if not comparison_df.empty
        else "No matching ADRC / CHADRC experiment pairs found."
    )

    return f"""# Batch Trajectory Analysis Report

## Input

- Log directory: `{Path(log_dir).as_posix()}`
- Log count: {len(summary_df)}

## Summary Table

{summary_table}

## Algorithm Comparison

{comparison_table}

## Key Findings

{build_key_findings(summary_df, comparison_df)}

## Recommendations

{build_recommendations(summary_df)}

## Output Files

- `reports/batch_summary.csv`
- `reports/batch_summary_table.md`
- `reports/algorithm_comparison.md`
- `outputs/batch_eavg_comparison.png`
- `outputs/batch_rmse_axis_comparison.png`

## Notes

This batch analyzer is offline only. It reuses the deterministic `compute_metrics` function and does not control real pneumatic hardware.
"""


def build_key_findings(summary_df: pd.DataFrame, comparison_df: pd.DataFrame) -> str:
    best = summary_df.loc[summary_df["e_avg"].idxmin()]
    worst = summary_df.loc[summary_df["e_avg"].idxmax()]
    lines = [
        (
            f"- Best eAvg: `{best['experiment_id']}` uses {best['algorithm']} on "
            f"{best['trajectory_type']} with {best['load_kg']:.3f} kg load "
            f"({best['e_avg']:.3f} mm)."
        ),
        (
            f"- Worst eAvg: `{worst['experiment_id']}` uses {worst['algorithm']} on "
            f"{worst['trajectory_type']} with {worst['load_kg']:.3f} kg load "
            f"({worst['e_avg']:.3f} mm)."
        ),
    ]
    warning_rows = summary_df[
        summary_df.get("metric_warnings", pd.Series("", index=summary_df.index))
        .fillna("")
        .astype(str)
        .str.strip()
        != ""
    ]
    for _, row in warning_rows.iterrows():
        lines.append(
            f"- Metric warning for `{row['experiment_id']}`: {row['metric_warnings']}"
        )

    if comparison_df.empty:
        lines.append("- ADRC vs CHADRC: no matched trajectory/load pairs are available.")
    else:
        for _, row in comparison_df.iterrows():
            if row["Improvement (%)"] == "N/A":
                continue
            change = float(row["Improvement (%)"])
            if change > 0:
                lines.append(
                    f"- For {row['Trajectory']} at {row['Load (kg)']:.3f} kg, "
                    f"CHADRC reduced eAvg by {change:.3f}% compared with ADRC."
                )
            else:
                lines.append(
                    f"- For {row['Trajectory']} at {row['Load (kg)']:.3f} kg, "
                    "CHADRC did not reduce eAvg; this condition needs further review."
                )

    lines.extend(_trajectory_findings(summary_df))
    lines.extend(_load_findings(summary_df))
    return "\n".join(lines)


def build_recommendations(summary_df: pd.DataFrame) -> str:
    worst = summary_df.loc[summary_df["e_avg"].idxmax()]
    return "\n".join(
        [
            (
                f"1. Review `{worst['experiment_id']}` first, and extract a "
                f"window around t = {worst['max_error_time']:.3f} s with +/-0.2 s."
            ),
            (
                "2. For the trajectory with the largest error, run a low-speed "
                "same-trajectory experiment to check whether pneumatic delay and "
                "proportional-valve response dominate the error."
            ),
            (
                "3. For ADRC and CHADRC matched conditions, keep trajectory, load, "
                "and air pressure unchanged, and change only the control algorithm."
            ),
            (
                "4. If load experiments show larger error, record air pressure, "
                "valve voltage, u1/u2/u3, and cylinder pressure in the next run."
            ),
            "5. Change only one variable per experiment so the error source remains identifiable.",
            "6. Run Safety Checker and get human approval before any real hardware experiment.",
        ]
    )


def dataframe_to_markdown(df: pd.DataFrame, numeric_decimals: int = 3) -> str:
    headers = list(df.columns)
    alignments = ["---:" if _is_numeric_series(df[column]) else "---" for column in headers]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]
    for _, row in df.iterrows():
        lines.append(
            "| "
            + " | ".join(_format_value(row[column], numeric_decimals) for column in headers)
            + " |"
        )
    return "\n".join(lines)


def _extract_metadata(df: pd.DataFrame, path: Path) -> dict[str, float | str]:
    inferred = _infer_metadata_from_name(path.stem)
    metadata: dict[str, float | str] = {
        "experiment_id": _first_value(df, "experiment_id", inferred["experiment_id"]),
        "algorithm": str(_first_value(df, "algorithm", inferred["algorithm"])).upper(),
        "trajectory_type": _first_value(
            df, "trajectory_type", inferred["trajectory_type"]
        ),
        "load_kg": float(_first_value(df, "load_kg", inferred["load_kg"])),
    }
    return metadata


def _infer_metadata_from_name(stem: str) -> dict[str, float | str]:
    parts = stem.lower().split("_")
    algorithm = "ADRC" if "adrc" in parts and "chadrc" not in parts else "CHADRC" if "chadrc" in parts else "unknown"
    trajectory = "star" if "star" in parts else "spiral" if "spiral" in parts else "unknown"
    load_kg = 1.0 if "1kg" in parts or ("load" in parts and "no" not in parts) else 0.0
    return {
        "experiment_id": stem,
        "algorithm": algorithm,
        "trajectory_type": trajectory,
        "load_kg": load_kg,
    }


def _first_value(df: pd.DataFrame, column: str, default: float | str) -> float | str:
    if column not in df.columns or df.empty:
        return default
    return df[column].iloc[0]


def _format_value(value: object, decimals: int) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.{decimals}f}"
    return str(value)


def _is_numeric_series(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) or all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in series.dropna()
    )


def _trajectory_findings(summary_df: pd.DataFrame) -> Iterable[str]:
    means = summary_df.groupby("trajectory_type")["e_avg"].mean()
    if {"star", "spiral"}.issubset(set(means.index)) and means["star"] > means["spiral"]:
        return [
            (
                f"- Star trajectory mean eAvg ({means['star']:.3f} mm) is higher "
                f"than spiral ({means['spiral']:.3f} mm), which may relate to "
                "trajectory corners, velocity changes, pneumatic delay, or "
                "proportional-valve response."
            )
        ]
    return []


def _load_findings(summary_df: pd.DataFrame) -> Iterable[str]:
    means = summary_df.groupby("load_kg")["e_avg"].mean()
    if 0.0 in means.index and 1.0 in means.index and means[1.0] > means[0.0]:
        return [
            (
                f"- The 1 kg load mean eAvg ({means[1.0]:.3f} mm) is higher than "
                f"no-load ({means[0.0]:.3f} mm), so load disturbance compensation, "
                "observer parameters, and cylinder output capability should be checked."
            )
        ]
    return []
