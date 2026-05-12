from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class SafetyIssue:
    level: str
    field: str
    message: str


@dataclass
class SafetyCheckResult:
    is_safe: bool
    requires_human_approval: bool
    issues: list[SafetyIssue]


def _get_nested(config: dict[str, Any], path: str) -> Any:
    current: Any = config
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _add_missing_issue(issues: list[SafetyIssue], field: str) -> None:
    issues.append(
        SafetyIssue(
            level="danger",
            field=field,
            message=f"Missing required field: {field}",
        )
    )


def _as_float(value: Any, field: str, issues: list[SafetyIssue]) -> float | None:
    if value is None:
        _add_missing_issue(issues, field)
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        issues.append(
            SafetyIssue(
                level="danger",
                field=field,
                message=f"Field must be numeric: {field}",
            )
        )
        return None


def check_experiment_config(config: dict) -> SafetyCheckResult:
    """Check an experiment config without issuing any hardware command."""

    issues: list[SafetyIssue] = []

    air_pressure = _as_float(config.get("air_pressure_mpa"), "air_pressure_mpa", issues)
    if air_pressure is not None and not 0.03 <= air_pressure <= 0.7:
        issues.append(
            SafetyIssue(
                level="danger",
                field="air_pressure_mpa",
                message="Air pressure must be between 0.03 and 0.7 MPa.",
            )
        )

    valve_min = _as_float(
        config.get("valve_voltage_min"), "valve_voltage_min", issues
    )
    if valve_min is not None and valve_min < 0:
        issues.append(
            SafetyIssue(
                level="danger",
                field="valve_voltage_min",
                message="Valve voltage minimum must be greater than or equal to 0 V.",
            )
        )

    valve_max = _as_float(
        config.get("valve_voltage_max"), "valve_voltage_max", issues
    )
    if valve_max is not None and valve_max > 10:
        issues.append(
            SafetyIssue(
                level="danger",
                field="valve_voltage_max",
                message="Valve voltage maximum must be less than or equal to 10 V.",
            )
        )

    stroke_min = _as_float(
        _get_nested(config, "cylinder.stroke_min_mm"),
        "cylinder.stroke_min_mm",
        issues,
    )
    if stroke_min is not None and stroke_min < 0:
        issues.append(
            SafetyIssue(
                level="danger",
                field="cylinder.stroke_min_mm",
                message="Cylinder stroke minimum must be greater than or equal to 0 mm.",
            )
        )

    stroke_max = _as_float(
        _get_nested(config, "cylinder.stroke_max_mm"),
        "cylinder.stroke_max_mm",
        issues,
    )
    if stroke_max is not None and stroke_max > 200:
        issues.append(
            SafetyIssue(
                level="danger",
                field="cylinder.stroke_max_mm",
                message="Cylinder stroke maximum must be less than or equal to 200 mm.",
            )
        )

    max_speed = _as_float(
        _get_nested(config, "trajectory.max_speed_mm_s"),
        "trajectory.max_speed_mm_s",
        issues,
    )
    if max_speed is not None and max_speed > 1000:
        issues.append(
            SafetyIssue(
                level="warning",
                field="trajectory.max_speed_mm_s",
                message="Trajectory speed is above 1000 mm/s and should be reviewed.",
            )
        )

    z_min = _as_float(
        _get_nested(config, "trajectory.z_min_mm"), "trajectory.z_min_mm", issues
    )
    if z_min is not None and not -500 <= z_min <= -350:
        issues.append(
            SafetyIssue(
                level="warning",
                field="trajectory.z_min_mm",
                message="Trajectory z_min_mm should stay within -500 to -350 mm.",
            )
        )

    z_max = _as_float(
        _get_nested(config, "trajectory.z_max_mm"), "trajectory.z_max_mm", issues
    )
    if z_max is not None and not -500 <= z_max <= -350:
        issues.append(
            SafetyIssue(
                level="warning",
                field="trajectory.z_max_mm",
                message="Trajectory z_max_mm should stay within -500 to -350 mm.",
            )
        )

    human_approval_value = _get_nested(config, "controller.requires_human_approval")
    if human_approval_value is None:
        requires_human_approval = True
        issues.append(
            SafetyIssue(
                level="warning",
                field="controller.requires_human_approval",
                message=(
                    "Human approval flag is missing; defaulting to required "
                    "before using a real platform."
                ),
            )
        )
    else:
        requires_human_approval = human_approval_value is True

    if human_approval_value is not None and human_approval_value is not True:
        issues.append(
            SafetyIssue(
                level="warning",
                field="controller.requires_human_approval",
                message="Human approval is recommended before using a real platform.",
            )
        )

    is_safe = not any(issue.level == "danger" for issue in issues)
    return SafetyCheckResult(
        is_safe=is_safe,
        requires_human_approval=requires_human_approval,
        issues=issues,
    )
