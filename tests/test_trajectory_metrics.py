from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import autolab_agent.trajectory_metrics as trajectory_metrics
from autolab_agent.trajectory_metrics import (
    CORE_REQUIRED_COLUMNS,
    LogValidationError,
    REQUIRED_COLUMNS,
    _validate_required_series_lengths,
    compute_metrics,
)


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

    with pytest.raises(LogValidationError, match="Missing required columns: actual_z"):
        compute_metrics(df)


def test_required_columns_are_core_metric_columns() -> None:
    assert REQUIRED_COLUMNS == set(CORE_REQUIRED_COLUMNS)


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
    assert metrics.e_rms_status == "available"
    assert metrics.warnings == ()


def test_empty_dataframe_is_rejected() -> None:
    with pytest.raises(LogValidationError, match="empty"):
        compute_metrics(make_base_df().iloc[0:0])


def test_non_numeric_required_field_is_rejected() -> None:
    df = make_base_df()
    df["actual_x"] = [0.0, "bad", 2.0]

    with pytest.raises(LogValidationError, match="actual_x.*non-numeric"):
        compute_metrics(df)


def test_nan_required_field_is_rejected() -> None:
    df = make_base_df()
    df.loc[1, "target_y"] = np.nan

    with pytest.raises(LogValidationError, match="target_y.*NaN"):
        compute_metrics(df)


def test_inf_required_field_is_rejected() -> None:
    df = make_base_df()
    df.loc[1, "actual_z"] = np.inf

    with pytest.raises(LogValidationError, match="actual_z.*Inf"):
        compute_metrics(df)


def test_invalid_timestamp_is_rejected() -> None:
    df = make_base_df()
    df["time"] = [0.0, "not-a-time", 2.0]

    with pytest.raises(LogValidationError, match="time.*non-numeric"):
        compute_metrics(df)


def test_single_timestamp_sample_is_rejected() -> None:
    df = make_base_df().iloc[:1]

    with pytest.raises(LogValidationError, match="time.*at least two samples"):
        compute_metrics(df)


def test_non_monotonic_time_is_rejected() -> None:
    df = make_base_df()
    df["time"] = [0.0, 2.0, 1.0]

    with pytest.raises(LogValidationError, match="time.*strictly increasing"):
        compute_metrics(df)


def test_optional_drive_error_columns_missing_marks_erms_unavailable() -> None:
    df = make_base_df().drop(columns=["l1_error", "l2_error", "l3_error"])

    metrics = compute_metrics(df)

    assert metrics.rmse_x == 0.0
    assert metrics.e_avg == 0.0
    assert metrics.e_rms is None
    assert metrics.e_rms_status == "unavailable"
    assert metrics.warnings
    assert "missing optional drive error columns" in metrics.warnings[0]


@pytest.mark.parametrize(
    ("column", "value", "expected"),
    [
        ("l1_error", "bad", "l1_error contains non-numeric data"),
        ("l2_error", np.nan, "l2_error contains NaN"),
        ("l3_error", np.inf, "l3_error contains Inf"),
    ],
)
def test_invalid_optional_drive_error_marks_erms_unavailable(
    column: str,
    value: object,
    expected: str,
) -> None:
    df = make_base_df()
    df[column] = [0.0, value, 0.0]

    metrics = compute_metrics(df)

    assert metrics.e_avg == 0.0
    assert metrics.e_rms is None
    assert metrics.e_rms_status == "unavailable"
    assert metrics.warnings == (f"drive eRMS unavailable: {expected}",)


def test_required_series_length_mismatch_is_rejected() -> None:
    with pytest.raises(LogValidationError, match="Required series length mismatch"):
        _validate_required_series_lengths(
            {
                "time": pd.Series([0.0, 1.0]),
                "target_x": pd.Series([0.0]),
            }
        )


@pytest.mark.parametrize("bad_metric_value", [np.nan, np.inf])
def test_non_finite_computed_metric_is_rejected(
    monkeypatch,
    bad_metric_value: float,
) -> None:
    monkeypatch.setattr(
        trajectory_metrics,
        "rmse",
        lambda _target, _actual: bad_metric_value,
    )

    with pytest.raises(LogValidationError, match="rmse_x.*not finite"):
        compute_metrics(make_base_df())
