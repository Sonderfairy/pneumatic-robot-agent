from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from autolab_agent.batch_analyzer import (
    analyze_log_directory,
    analyze_log_file,
    build_algorithm_comparison,
    build_batch_report,
    build_summary_table,
)
from autolab_agent.trajectory_metrics import LogValidationError


def write_log(path: Path, offset: float) -> None:
    stem = path.stem
    algorithm = "CHADRC" if stem.startswith("chadrc") else "ADRC"
    trajectory = "spiral"
    load_kg = 0.0
    df = pd.DataFrame(
        {
            "experiment_id": stem,
            "algorithm": algorithm,
            "trajectory_type": trajectory,
            "load_kg": load_kg,
            "time": [0.0, 1.0, 2.0],
            "target_x": [0.0, 1.0, 2.0],
            "target_y": [0.0, 1.0, 2.0],
            "target_z": [0.0, 1.0, 2.0],
            "actual_x": [offset, 1.0 + offset, 2.0 + offset],
            "actual_y": [0.0, 1.0, 2.0],
            "actual_z": [0.0, 1.0, 2.0],
            "l1_error": [0.0, 0.0, 0.0],
            "l2_error": [0.0, 0.0, 0.0],
            "l3_error": [0.0, 0.0, 0.0],
        }
    )
    df.to_csv(path, index=False)


def test_analyze_log_directory_returns_one_row_per_csv(tmp_path) -> None:
    write_log(tmp_path / "a.csv", 1.0)
    write_log(tmp_path / "b.csv", 2.0)

    summary = analyze_log_directory(tmp_path)

    assert list(summary["experiment_id"]) == ["a", "b"]
    assert list(summary["sample_count"]) == [3, 3]
    assert summary.loc[0, "rmse_x"] == pytest.approx(1.0)
    assert summary.loc[1, "rmse_x"] == pytest.approx(2.0)


def test_analyze_log_directory_requires_csv_files(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="No CSV experiment logs"):
        analyze_log_directory(tmp_path)


def test_build_batch_report_mentions_outputs(tmp_path) -> None:
    write_log(tmp_path / "a.csv", 1.0)
    summary = analyze_log_directory(tmp_path)

    report = build_batch_report(summary, "data/experiment_logs")

    assert "# Batch Trajectory Analysis Report" in report
    assert "reports/batch_summary.csv" in report
    assert "outputs/batch_eavg_comparison.png" in report


def test_build_summary_table_uses_report_headers(tmp_path) -> None:
    write_log(tmp_path / "adrc_spiral_no_load.csv", 1.0)
    summary = analyze_log_directory(tmp_path)

    table = build_summary_table(summary)

    assert "Experiment" in table
    assert "End-effector eAvg (mm)" in table
    assert "1.000" in table


def test_build_algorithm_comparison_pairs_adrc_and_chadrc(tmp_path) -> None:
    write_log(tmp_path / "adrc_spiral_no_load.csv", 2.0)
    write_log(tmp_path / "chadrc_spiral_no_load.csv", 1.0)
    summary = analyze_log_directory(tmp_path)

    comparison = build_algorithm_comparison(summary)

    assert comparison.loc[0, "Better Algorithm"] == "CHADRC"
    assert comparison.loc[0, "Improvement (%)"] == pytest.approx(50.0)


def test_analyze_log_file_reports_bad_csv_name_and_reason(tmp_path) -> None:
    bad_path = tmp_path / "bad_log.csv"
    write_log(bad_path, 1.0)
    df = pd.read_csv(bad_path)
    df["actual_x"] = [1.0, "bad", 3.0]
    df.to_csv(bad_path, index=False)

    with pytest.raises(LogValidationError, match="bad_log.csv: actual_x.*non-numeric"):
        analyze_log_file(bad_path)


def test_bad_file_in_directory_does_not_produce_pseudo_success(tmp_path) -> None:
    write_log(tmp_path / "good_log.csv", 1.0)
    bad_path = tmp_path / "bad_log.csv"
    write_log(bad_path, 2.0)
    df = pd.read_csv(bad_path)
    df.loc[1, "target_y"] = float("nan")
    df.to_csv(bad_path, index=False)

    with pytest.raises(LogValidationError, match="bad_log.csv: target_y.*NaN"):
        analyze_log_directory(tmp_path)


def test_batch_summary_marks_missing_drive_erms_unavailable(tmp_path) -> None:
    path = tmp_path / "adrc_spiral_no_load.csv"
    write_log(path, 1.0)
    df = pd.read_csv(path).drop(columns=["l1_error", "l2_error", "l3_error"])
    df.to_csv(path, index=False)

    summary = analyze_log_directory(tmp_path)

    assert summary.loc[0, "rmse_x"] == pytest.approx(1.0)
    assert summary.loc[0, "e_rms"] == "unavailable"
    assert "missing optional drive error columns" in summary.loc[0, "metric_warnings"]
