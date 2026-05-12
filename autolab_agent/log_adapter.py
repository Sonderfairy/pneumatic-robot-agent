from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


UNIFIED_COLUMNS = [
    "time",
    "target_x",
    "target_y",
    "target_z",
    "actual_x",
    "actual_y",
    "actual_z",
    "l1_error",
    "l2_error",
    "l3_error",
    "experiment_id",
    "algorithm",
    "trajectory_type",
    "load_kg",
]

REQUIRED_SIGNAL_COLUMNS = [
    "time",
    "target_x",
    "target_y",
    "target_z",
    "actual_x",
    "actual_y",
    "actual_z",
]

OPTIONAL_ERROR_COLUMNS = ["l1_error", "l2_error", "l3_error"]
METADATA_COLUMNS = ["experiment_id", "algorithm", "trajectory_type", "load_kg"]


def load_field_mapping(path: Path) -> dict[str, str]:
    """Load a unified-column to source-column mapping from JSON."""

    with path.open("r", encoding="utf-8-sig") as input_file:
        mapping = json.load(input_file)
    if not isinstance(mapping, dict):
        raise ValueError(f"Field mapping must be a JSON object: {path}")
    return {str(key): str(value) for key, value in mapping.items()}


def convert_dataframe(
    df: pd.DataFrame,
    field_mapping: dict[str, str],
    metadata: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Convert a raw LabVIEW/cRIO-like DataFrame to the unified log schema."""

    metadata = metadata or {}
    warnings: list[str] = []
    converted = pd.DataFrame(index=df.index)

    missing_required: list[str] = []
    for column in REQUIRED_SIGNAL_COLUMNS:
        source_column = field_mapping.get(column, column)
        if source_column not in df.columns:
            missing_required.append(f"{column} <- {source_column}")
            continue
        converted[column] = df[source_column]

    if missing_required:
        raise ValueError(
            "Missing required columns in raw log: " + ", ".join(missing_required)
        )

    for column in OPTIONAL_ERROR_COLUMNS:
        source_column = field_mapping.get(column, column)
        if source_column in df.columns:
            converted[column] = df[source_column]
        else:
            converted[column] = np.nan
            warnings.append(
                f"{column} not found in raw log; filled with NaN. Drive eRMS cannot be trusted until this signal is collected."
            )

    for column in METADATA_COLUMNS:
        source_column = field_mapping.get(column)
        if source_column and source_column in df.columns:
            converted[column] = df[source_column]
        elif column in metadata:
            converted[column] = metadata[column]
        else:
            converted[column] = default_metadata_value(column)
            warnings.append(
                f"{column} not found in raw log or metadata; filled with default value {default_metadata_value(column)!r}."
            )

    return converted[UNIFIED_COLUMNS], warnings


def convert_real_log_csv(
    input_csv: Path,
    output_csv: Path,
    field_mapping: dict[str, str],
    metadata: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Read a raw CSV, convert it, and save the unified CSV."""

    raw_df = pd.read_csv(input_csv)
    converted_df, warnings = convert_dataframe(raw_df, field_mapping, metadata)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    converted_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return converted_df, warnings


def build_conversion_report(
    input_csv: Path,
    output_csv: Path,
    field_mapping: dict[str, str],
    warnings: list[str],
) -> str:
    """Build a Markdown report for one real-log conversion."""

    lines = [
        "# Real Log Conversion Report",
        "",
        "## Input",
        "",
        f"- Raw CSV: `{input_csv.as_posix()}`",
        f"- Unified CSV: `{output_csv.as_posix()}`",
        "",
        "## Field Mapping",
        "",
        "| Unified Field | Source Field |",
        "|---|---|",
    ]
    for unified_field in UNIFIED_COLUMNS:
        lines.append(
            f"| {unified_field} | {field_mapping.get(unified_field, unified_field)} |"
        )

    lines.extend(["", "## Warnings", ""])
    if warnings:
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("No conversion warnings.")

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "If `l1_error`, `l2_error`, or `l3_error` are filled with NaN, drive-arm eRMS should not be used as a trusted metric until those signals are collected.",
            "The converted CSV is intended for offline analysis only and does not control real hardware.",
            "",
        ]
    )
    return "\n".join(lines)


def default_metadata_value(column: str) -> str | float:
    defaults: dict[str, str | float] = {
        "experiment_id": "unknown_experiment",
        "algorithm": "unknown",
        "trajectory_type": "unknown",
        "load_kg": 0.0,
    }
    return defaults[column]
