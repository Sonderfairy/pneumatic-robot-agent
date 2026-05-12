from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from autolab_agent.trajectory_metrics import compute_metrics


def make_base_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time": [0.0, 1.0, 2.0],
            "target_x": [0.0, 1.0, 2.0],
            "target_y": [0.0, 1.0, 2.0],
            "target_z": [0.0, 1.0, 2.0],
            "actual_x": [0.0, 1.0, 2.0],
            "actual_y": [0.0, 1.0, 2.0],
            "actual_z": [0.0, 1.0, 2.0],
            "l1_error": [0.0, 0.0, 0.0],
            "l2_error": [0.0, 0.0, 0.0],
            "l3_error": [0.0, 0.0, 0.0],
        }
    )


def test_zero_error_metrics_are_zero() -> None:
    metrics = compute_metrics(make_base_df())

    assert metrics.rmse_x == 0.0
    assert metrics.rmse_y == 0.0
    assert metrics.rmse_z == 0.0
    assert metrics.e_rms == 0.0
    assert metrics.e_avg == 0.0
    assert metrics.max_error == 0.0
    assert metrics.max_error_time == 0.0


def test_missing_columns_raise_clear_error() -> None:
    df = make_base_df().drop(columns=["actual_z", "l3_error"])

    with pytest.raises(ValueError, match="Missing columns"):
        compute_metrics(df)


def test_nonzero_error_metrics_are_reasonable() -> None:
    df = make_base_df()
    df["actual_x"] = [1.0, 2.0, 3.0]
    df["actual_y"] = [0.0, 1.0, 2.0]
    df["actual_z"] = [0.0, 3.0, 2.0]
    df["l1_error"] = [1.0, 1.0, 1.0]
    df["l2_error"] = [2.0, 2.0, 2.0]
    df["l3_error"] = [2.0, 2.0, 2.0]

    metrics = compute_metrics(df)

    assert metrics.rmse_x == pytest.approx(1.0)
    assert metrics.rmse_y == pytest.approx(0.0)
    assert metrics.rmse_z == pytest.approx(np.sqrt(4 / 3))
    assert metrics.e_rms == pytest.approx(np.sqrt(3.0))
    assert metrics.e_avg == pytest.approx((1.0 + np.sqrt(5.0) + 1.0) / 3)
    assert metrics.max_error == pytest.approx(np.sqrt(5.0))
    assert metrics.max_error_time == pytest.approx(1.0)
