from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from autolab_agent.batch_analyzer import (
    build_algorithm_comparison_table,
    build_batch_report,
    build_summary_table,
    analyze_log_directory,
)
from autolab_agent.io_utils import write_csv_utf8_sig, write_markdown


def plot_eavg(summary_df, output_path: Path) -> None:
    plt.figure(figsize=(10, 5))
    plt.bar(summary_df["experiment_id"], summary_df["e_avg"], color="#2f6f73")
    plt.ylabel("End-effector eAvg (mm)")
    plt.title("Batch End-effector Average Error")
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_rmse_axes(summary_df, output_path: Path) -> None:
    axis = summary_df.set_index("experiment_id")[["rmse_x", "rmse_y", "rmse_z"]]
    axis.plot(kind="bar", figsize=(10, 5))
    plt.ylabel("RMSE (mm)")
    plt.title("Batch RMSE Axis Comparison")
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> None:
    log_dir = PROJECT_ROOT / "data" / "experiment_logs"
    report_dir = PROJECT_ROOT / "reports"
    output_dir = PROJECT_ROOT / "outputs"
    summary_path = report_dir / "batch_summary.csv"
    summary_table_path = report_dir / "batch_summary_table.md"
    comparison_path = report_dir / "algorithm_comparison.md"
    report_path = report_dir / "batch_analysis_report.md"
    eavg_figure_path = output_dir / "batch_eavg_comparison.png"
    rmse_figure_path = output_dir / "batch_rmse_axis_comparison.png"

    summary_df = analyze_log_directory(log_dir)
    summary_table = build_summary_table(summary_df)
    compact_table = build_summary_table(summary_df, compact=True)
    comparison_table = build_algorithm_comparison_table(summary_df)

    report_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    write_csv_utf8_sig(summary_df, summary_path)
    write_markdown(summary_table_path, summary_table + "\n")
    write_markdown(comparison_path, comparison_table + "\n")
    write_markdown(report_path, build_batch_report(summary_df, "data/experiment_logs"))
    plot_eavg(summary_df, eavg_figure_path)
    plot_rmse_axes(summary_df, rmse_figure_path)

    print("Batch analysis completed.")
    print()
    print("Summary table:")
    print()
    print(compact_table)
    print()
    print("Saved files:")
    print("- reports/batch_summary.csv")
    print("- reports/batch_summary_table.md")
    print("- reports/algorithm_comparison.md")
    print("- reports/batch_analysis_report.md")
    print("- outputs/batch_eavg_comparison.png")
    print("- outputs/batch_rmse_axis_comparison.png")


if __name__ == "__main__":
    main()
