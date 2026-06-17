from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class LogValidationError(ValueError):
    """Raised when an offline trajectory log cannot be safely analyzed."""


@dataclass
class TrajectoryMetrics:
    rmse_x: float
    rmse_y: float
    rmse_z: float
    e_rms: float | None
    e_avg: float
    max_error: float
    max_error_time: float
    e_rms_status: str = "available"
    warnings: tuple[str, ...] = ()


CORE_REQUIRED_COLUMNS = (
    "time",
    "target_x",
    "target_y",
    "target_z",
    "actual_x",
    "actual_y",
    "actual_z",
)

OPTIONAL_DRIVE_ERROR_COLUMNS = (
    "l1_error",
    "l2_error",
    "l3_error",
)

REQUIRED_COLUMNS = set(CORE_REQUIRED_COLUMNS)


def rmse(target: np.ndarray, actual: np.ndarray) -> float:
    """Return the root mean square error between target and actual arrays."""

    target_array = np.asarray(target, dtype=float)
    actual_array = np.asarray(actual, dtype=float)
    return float(np.sqrt(np.mean((target_array - actual_array) ** 2)))


def validate_trajectory_log(df: pd.DataFrame) -> tuple[str, ...]:
    """Validate data quality for deterministic offline metric calculation."""

    if df.empty:
        raise LogValidationError("DataFrame is empty: no trajectory samples found")

    missing_columns = sorted(set(CORE_REQUIRED_COLUMNS).difference(df.columns))
    if missing_columns:
        raise LogValidationError(
            "Missing required columns: " + ", ".join(missing_columns)
        )

    _validate_required_series_lengths(
        {column: df[column] for column in CORE_REQUIRED_COLUMNS}
    )

    numeric_columns: dict[str, pd.Series] = {}
    for column in CORE_REQUIRED_COLUMNS:
        numeric = pd.to_numeric(df[column], errors="coerce")
        non_numeric = numeric.isna() & df[column].notna()
        if non_numeric.any():
            raise LogValidationError(f"{column}: contains non-numeric data")
        if numeric.isna().any():
            raise LogValidationError(f"{column}: contains NaN")
        values = numeric.to_numpy(dtype=float)
        if np.isinf(values).any():
            raise LogValidationError(f"{column}: contains Inf")
        numeric_columns[column] = numeric

    time_values = numeric_columns["time"].to_numpy(dtype=float)
    if len(time_values) < 2:
        raise LogValidationError("time: at least two samples are required")
    if not np.all(np.diff(time_values) > 0):
        raise LogValidationError("time: must be strictly increasing")

    warnings: list[str] = []
    missing_optional = [
        column for column in OPTIONAL_DRIVE_ERROR_COLUMNS if column not in df.columns
    ]
    if missing_optional:
        warnings.append(
            "drive eRMS unavailable: missing optional drive error columns "
            + ", ".join(missing_optional)
        )
        return tuple(warnings)

    for column in OPTIONAL_DRIVE_ERROR_COLUMNS:
        if len(df[column]) != len(df):
            warnings.append(
                f"drive eRMS unavailable: {column} length does not match DataFrame"
            )
            return tuple(warnings)
        numeric = pd.to_numeric(df[column], errors="coerce")
        non_numeric = numeric.isna() & df[column].notna()
        if non_numeric.any():
            warnings.append(
                f"drive eRMS unavailable: {column} contains non-numeric data"
            )
            return tuple(warnings)
        if numeric.isna().any():
            warnings.append(f"drive eRMS unavailable: {column} contains NaN")
            return tuple(warnings)
        if np.isinf(numeric.to_numpy(dtype=float)).any():
            warnings.append(f"drive eRMS unavailable: {column} contains Inf")
            return tuple(warnings)

    return tuple(warnings)


def _validate_required_series_lengths(series_by_column: dict[str, pd.Series]) -> None:
    lengths = {column: len(series) for column, series in series_by_column.items()}
    unique_lengths = set(lengths.values())
    if len(unique_lengths) != 1:
        details = ", ".join(
            f"{column}={length}" for column, length in sorted(lengths.items())
        )
        raise LogValidationError(
            "Required series length mismatch: " + details
        )


def _validated_metric(name: str, value: float) -> float:
    metric = float(value)
    if not np.isfinite(metric):
        raise LogValidationError(f"{name}: computed metric is not finite")
    return metric


def compute_metrics(df: pd.DataFrame) -> TrajectoryMetrics:
    """Compute offline trajectory tracking metrics from a CSV-like DataFrame."""

    warnings = validate_trajectory_log(df)

    error_x = df["target_x"].to_numpy(dtype=float) - df["actual_x"].to_numpy(dtype=float)
    error_y = df["target_y"].to_numpy(dtype=float) - df["actual_y"].to_numpy(dtype=float)
    error_z = df["target_z"].to_numpy(dtype=float) - df["actual_z"].to_numpy(dtype=float)

    e_rms: float | None
    e_rms_status = "available"
    if warnings:
        e_rms = None
        e_rms_status = "unavailable"
    else:
        l1_error = df["l1_error"].to_numpy(dtype=float)
        l2_error = df["l2_error"].to_numpy(dtype=float)
        l3_error = df["l3_error"].to_numpy(dtype=float)
        drive_error_mean = (l1_error**2 + l2_error**2 + l3_error**2) / 3
        e_rms = float(np.sqrt(np.mean(drive_error_mean)))

    euclidean_error = np.sqrt(error_x**2 + error_y**2 + error_z**2)
    max_error_index = int(np.argmax(euclidean_error))

    return TrajectoryMetrics(
        rmse_x=_validated_metric(
            "rmse_x", rmse(df["target_x"].to_numpy(), df["actual_x"].to_numpy())
        ),
        rmse_y=_validated_metric(
            "rmse_y", rmse(df["target_y"].to_numpy(), df["actual_y"].to_numpy())
        ),
        rmse_z=_validated_metric(
            "rmse_z", rmse(df["target_z"].to_numpy(), df["actual_z"].to_numpy())
        ),
        e_rms=_validated_metric("e_rms", e_rms) if e_rms is not None else None,
        e_avg=_validated_metric("e_avg", np.mean(euclidean_error)),
        max_error=_validated_metric("max_error", euclidean_error[max_error_index]),
        max_error_time=_validated_metric(
            "max_error_time", df["time"].iloc[max_error_index]
        ),
        e_rms_status=e_rms_status,
        warnings=warnings,
    )
