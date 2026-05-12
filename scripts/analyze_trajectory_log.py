from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from autolab_agent.trajectory_metrics import compute_metrics
from autolab_agent.io_utils import write_markdown


def format_mm(value: float) -> str:
    return f"{value:.4f} mm"


def main() -> None:
    log_path = PROJECT_ROOT / "data" / "sample_trajectory_log.csv"
    figure_path = PROJECT_ROOT / "outputs" / "trajectory_error.png"
    report_path = PROJECT_ROOT / "reports" / "trajectory_report.md"

    if not log_path.exists():
        raise FileNotFoundError(
            f"Log file not found: {log_path}. Run scripts/make_sample_experiment_log.py first."
        )

    df = pd.read_csv(log_path)
    metrics = compute_metrics(df)

    df["error_x"] = df["target_x"] - df["actual_x"]
    df["error_y"] = df["target_y"] - df["actual_y"]
    df["error_z"] = df["target_z"] - df["actual_z"]

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.plot(df["time"], df["error_x"], label="Error X")
    plt.plot(df["time"], df["error_y"], label="Error Y")
    plt.plot(df["time"], df["error_z"], label="Error Z")
    plt.xlabel("Time (s)")
    plt.ylabel("Error (mm)")
    plt.title("Trajectory Tracking Error")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(figure_path, dpi=160)
    plt.close()

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = f"""# Trajectory Tracking Report

## Input

- Log file: `data/sample_trajectory_log.csv`

## Metrics

| Metric | Value |
|---|---:|
| RMSE X | {format_mm(metrics.rmse_x)} |
| RMSE Y | {format_mm(metrics.rmse_y)} |
| RMSE Z | {format_mm(metrics.rmse_z)} |
| Drive eRMS | {format_mm(metrics.e_rms)} |
| End-effector eavg | {format_mm(metrics.e_avg)} |
| Max Euclidean Error | {format_mm(metrics.max_error)} |
| Max Error Time | {metrics.max_error_time:.4f} s |

## Initial Analysis

这个报告从驱动臂误差和末端三维误差两个层面评价轨迹跟踪。最大误差时刻需要优先检查。可能原因包括气动延迟、摩擦、扰动补偿不足、控制参数不合适。

## Output Figure

- `outputs/trajectory_error.png`
"""
    write_markdown(report_path, report)

    print(f"Report saved to {report_path}")
    print(f"Figure saved to {figure_path}")


if __name__ == "__main__":
    main()
