from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from autolab_agent.safety_checker import SafetyCheckResult, check_experiment_config
from autolab_agent.io_utils import write_markdown


def bool_text(value: bool) -> str:
    return "true" if value else "false"


def build_report(config_path: Path, result: SafetyCheckResult) -> str:
    relative_config = config_path.relative_to(PROJECT_ROOT).as_posix()
    lines = [
        "# Safety Check Report",
        "",
        "## Input",
        "",
        f"- Config file: `{relative_config}`",
        "",
        "## Result",
        "",
        f"- Safe: {bool_text(result.is_safe)}",
        f"- Requires human approval: {bool_text(result.requires_human_approval)}",
        "",
        "## Issues",
        "",
    ]

    if result.issues:
        lines.extend(
            [
                "| Level | Field | Message |",
                "|---|---|---|",
            ]
        )
        for issue in result.issues:
            lines.append(f"| {issue.level} | {issue.field} | {issue.message} |")
    else:
        lines.append("No safety issues found.")

    lines.extend(["", "## Recommendation", ""])
    if not result.is_safe:
        lines.append(
            "不建议下发该实验配置，需要先修改所有 danger 项，再重新进行安全检查。"
        )
    elif result.requires_human_approval:
        lines.append(
            "该配置通过自动检查，但仍需要人工确认后才能用于真实平台。"
        )
    else:
        lines.append(
            "该配置通过自动检查，但真实硬件实验仍建议保留人工确认。"
        )

    return "\n".join(lines) + "\n"


def print_result(result: SafetyCheckResult) -> None:
    print(f"Safe: {bool_text(result.is_safe)}")
    print(f"Requires human approval: {bool_text(result.requires_human_approval)}")
    if not result.issues:
        print("No safety issues found.")
        return

    print("Issues:")
    for issue in result.issues:
        print(f"- [{issue.level}] {issue.field}: {issue.message}")


def main() -> None:
    config_path = PROJECT_ROOT / "data" / "sample_experiment_config.json"
    report_path = PROJECT_ROOT / "reports" / "safety_check_report.md"

    with config_path.open("r", encoding="utf-8") as config_file:
        config = json.load(config_file)

    result = check_experiment_config(config)
    print_result(result)

    write_markdown(report_path, build_report(config_path, result))
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
