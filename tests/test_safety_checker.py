from __future__ import annotations

import copy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from autolab_agent.safety_checker import check_experiment_config


def valid_config() -> dict:
    return {
        "experiment_name": "sample_spiral_tracking",
        "air_pressure_mpa": 0.6,
        "valve_voltage_min": 0.0,
        "valve_voltage_max": 10.0,
        "trajectory": {
            "x_min_mm": -150,
            "x_max_mm": 150,
            "y_min_mm": -150,
            "y_max_mm": 150,
            "z_min_mm": -480,
            "z_max_mm": -400,
            "max_speed_mm_s": 800,
        },
        "cylinder": {
            "stroke_min_mm": 0,
            "stroke_max_mm": 200,
        },
        "controller": {
            "algorithm": "CHADRC",
            "requires_human_approval": True,
        },
    }


def test_valid_config_is_safe() -> None:
    result = check_experiment_config(valid_config())

    assert result.is_safe is True
    assert result.requires_human_approval is True
    assert result.issues == []


def test_air_pressure_above_limit_is_danger() -> None:
    config = copy.deepcopy(valid_config())
    config["air_pressure_mpa"] = 0.8

    result = check_experiment_config(config)

    assert result.is_safe is False
    assert any(
        issue.level == "danger" and issue.field == "air_pressure_mpa"
        for issue in result.issues
    )


def test_valve_voltage_max_above_limit_is_danger() -> None:
    config = copy.deepcopy(valid_config())
    config["valve_voltage_max"] = 11.0

    result = check_experiment_config(config)

    assert result.is_safe is False
    assert any(
        issue.level == "danger" and issue.field == "valve_voltage_max"
        for issue in result.issues
    )


def test_high_trajectory_speed_is_warning_but_safe() -> None:
    config = copy.deepcopy(valid_config())
    config["trajectory"]["max_speed_mm_s"] = 1200

    result = check_experiment_config(config)

    assert result.is_safe is True
    assert any(
        issue.level == "warning" and issue.field == "trajectory.max_speed_mm_s"
        for issue in result.issues
    )


def test_missing_air_pressure_is_danger_without_key_error() -> None:
    config = copy.deepcopy(valid_config())
    del config["air_pressure_mpa"]

    result = check_experiment_config(config)

    assert result.is_safe is False
    assert any(
        issue.level == "danger" and issue.field == "air_pressure_mpa"
        for issue in result.issues
    )
