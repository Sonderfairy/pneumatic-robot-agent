from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class TrajectoryMetrics:
    rmse_x: float
    rmse_y: float
    rmse_z: float
    e_rms: float
    e_avg: float
    max_error: float
    max_error_time: float


REQUIRED_COLUMNS = {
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
}


def rmse(target: np.ndarray, actual: np.ndarray) -> float:
    """Return the root mean square error between target and actual arrays."""

    target_array = np.asarray(target, dtype=float)
    actual_array = np.asarray(actual, dtype=float)
    return float(np.sqrt(np.mean((target_array - actual_array) ** 2)))


def compute_metrics(df: pd.DataFrame) -> TrajectoryMetrics:
    """Compute offline trajectory tracking metrics from a CSV-like DataFrame."""

    missing_columns = sorted(REQUIRED_COLUMNS.difference(df.columns))
    if missing_columns:
        raise ValueError(f"Missing columns: {', '.join(missing_columns)}")

    error_x = df["target_x"].to_numpy(dtype=float) - df["actual_x"].to_numpy(dtype=float)
    error_y = df["target_y"].to_numpy(dtype=float) - df["actual_y"].to_numpy(dtype=float)
    error_z = df["target_z"].to_numpy(dtype=float) - df["actual_z"].to_numpy(dtype=float)

    l1_error = df["l1_error"].to_numpy(dtype=float)
    l2_error = df["l2_error"].to_numpy(dtype=float)
    l3_error = df["l3_error"].to_numpy(dtype=float)

    drive_error_mean = (l1_error**2 + l2_error**2 + l3_error**2) / 3
    e_rms = np.sqrt(np.mean(drive_error_mean))

    euclidean_error = np.sqrt(error_x**2 + error_y**2 + error_z**2)
    max_error_index = int(np.argmax(euclidean_error))

    return TrajectoryMetrics(
        rmse_x=float(rmse(df["target_x"].to_numpy(), df["actual_x"].to_numpy())),
        rmse_y=float(rmse(df["target_y"].to_numpy(), df["actual_y"].to_numpy())),
        rmse_z=float(rmse(df["target_z"].to_numpy(), df["actual_z"].to_numpy())),
        e_rms=float(e_rms),
        e_avg=float(np.mean(euclidean_error)),
        max_error=float(euclidean_error[max_error_index]),
        max_error_time=float(df["time"].iloc[max_error_index]),
    )
