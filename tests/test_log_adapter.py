import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autolab_agent.log_adapter import (
    UNIFIED_COLUMNS,
    build_conversion_report,
    convert_dataframe,
    convert_real_log_csv,
    load_field_mapping,
)


def raw_labview_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Time_s": [0.0, 0.1],
            "X_ref_mm": [1.0, 2.0],
            "Y_ref_mm": [3.0, 4.0],
            "Z_ref_mm": [-420.0, -421.0],
            "X_meas_mm": [1.1, 1.9],
            "Y_meas_mm": [3.1, 3.9],
            "Z_meas_mm": [-419.8, -421.2],
            "Arm1_Error_mm": [0.1, 0.2],
            "Arm2_Error_mm": [0.2, 0.3],
            "Arm3_Error_mm": [0.3, 0.4],
        }
    )


def field_mapping() -> dict[str, str]:
    return {
        "time": "Time_s",
        "target_x": "X_ref_mm",
        "target_y": "Y_ref_mm",
        "target_z": "Z_ref_mm",
        "actual_x": "X_meas_mm",
        "actual_y": "Y_meas_mm",
        "actual_z": "Z_meas_mm",
        "l1_error": "Arm1_Error_mm",
        "l2_error": "Arm2_Error_mm",
        "l3_error": "Arm3_Error_mm",
    }


def test_convert_dataframe_with_mapping_and_metadata() -> None:
    converted, warnings = convert_dataframe(
        raw_labview_df(),
        field_mapping(),
        {
            "experiment_id": "exp_001",
            "algorithm": "CHADRC",
            "trajectory_type": "spiral",
            "load_kg": 1.0,
        },
    )

    assert list(converted.columns) == UNIFIED_COLUMNS
    assert warnings == []
    assert converted["experiment_id"].iloc[0] == "exp_001"
    assert converted["algorithm"].iloc[0] == "CHADRC"
    assert converted["load_kg"].iloc[0] == 1.0


def test_missing_drive_errors_are_filled_with_nan() -> None:
    raw = raw_labview_df().drop(
        columns=["Arm1_Error_mm", "Arm2_Error_mm", "Arm3_Error_mm"]
    )
    converted, warnings = convert_dataframe(raw, field_mapping())

    assert converted["l1_error"].isna().all()
    assert converted["l2_error"].isna().all()
    assert converted["l3_error"].isna().all()
    assert len(warnings) == 7
    assert any("l1_error not found" in warning for warning in warnings)


def test_missing_required_column_raises_value_error() -> None:
    raw = raw_labview_df().drop(columns=["X_ref_mm"])

    with pytest.raises(ValueError, match="Missing required columns"):
        convert_dataframe(raw, field_mapping())


def test_load_field_mapping_reads_json(tmp_path: Path) -> None:
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps(field_mapping()), encoding="utf-8")

    loaded = load_field_mapping(path)

    assert loaded["target_x"] == "X_ref_mm"


def test_convert_real_log_csv_writes_output(tmp_path: Path) -> None:
    input_csv = tmp_path / "raw.csv"
    output_csv = tmp_path / "converted.csv"
    raw_labview_df().to_csv(input_csv, index=False)

    converted, warnings = convert_real_log_csv(
        input_csv,
        output_csv,
        field_mapping(),
        {"experiment_id": "exp_002"},
    )

    assert output_csv.exists()
    assert list(converted.columns) == UNIFIED_COLUMNS
    assert warnings


def test_build_conversion_report_mentions_nan_warning(tmp_path: Path) -> None:
    report = build_conversion_report(
        tmp_path / "raw.csv",
        tmp_path / "converted.csv",
        field_mapping(),
        ["l1_error not found in raw log; filled with NaN."],
    )

    assert "Real Log Conversion Report" in report
    assert "filled with NaN" in report
    assert "l1_error" in report
