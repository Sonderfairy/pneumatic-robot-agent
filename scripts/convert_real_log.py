from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from autolab_agent.io_utils import write_markdown
from autolab_agent.log_adapter import (
    build_conversion_report,
    convert_real_log_csv,
    load_field_mapping,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert LabVIEW/cRIO exported CSV logs to the unified trajectory schema."
    )
    parser.add_argument("input_csv", type=Path, help="Raw real experiment CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/experiment_logs/converted_real_log.csv"),
        help="Unified output CSV path.",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=None,
        help="JSON mapping from unified fields to raw CSV columns.",
    )
    parser.add_argument("--experiment-id", default="real_experiment")
    parser.add_argument("--algorithm", default="unknown")
    parser.add_argument("--trajectory-type", default="unknown")
    parser.add_argument("--load-kg", type=float, default=0.0)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/real_log_conversion_report.md"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mapping = load_field_mapping(args.mapping) if args.mapping else {}
    metadata = {
        "experiment_id": args.experiment_id,
        "algorithm": args.algorithm,
        "trajectory_type": args.trajectory_type,
        "load_kg": args.load_kg,
    }

    _, warnings = convert_real_log_csv(
        input_csv=args.input_csv,
        output_csv=args.output,
        field_mapping=mapping,
        metadata=metadata,
    )
    write_markdown(
        args.report,
        build_conversion_report(args.input_csv, args.output, mapping, warnings),
    )

    print(f"Converted log saved to {args.output}")
    print(f"Report saved to {args.report}")
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"- {warning}")


if __name__ == "__main__":
    main()
