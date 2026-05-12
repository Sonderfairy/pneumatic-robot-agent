from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

GENERATED_SAMPLE_FILES = [
    "adrc_baseline.csv",
    "chadrc_baseline.csv",
    "chadrc_low_speed.csv",
    "chadrc_load_disturbance.csv",
    "adrc_spiral_no_load.csv",
    "chadrc_spiral_no_load.csv",
    "adrc_spiral_1kg.csv",
    "chadrc_spiral_1kg.csv",
    "adrc_star_no_load.csv",
    "chadrc_star_no_load.csv",
    "adrc_star_1kg.csv",
    "chadrc_star_1kg.csv",
]


def make_log(
    output_path: Path,
    experiment_id: str,
    algorithm: str,
    trajectory_type: str,
    load_kg: float,
    seed: int,
    noise_xy: float,
    noise_z: float,
    lag_s: float,
    drive_error_scale: float,
) -> None:
    rng = np.random.default_rng(seed)
    time = np.linspace(0, 4, 401)
    phase = 2 * np.pi * time / 4
    lag_phase = 2 * np.pi * np.clip(time - lag_s, 0, None) / 4

    if trajectory_type == "star":
        target_x = 120 * np.sin(phase) + 25 * np.sin(5 * phase)
        target_y = 120 * np.cos(phase) - 25 * np.cos(5 * phase)
        target_z = -420 + 18 * np.sin(2 * phase)
    else:
        target_x = 150 * np.sin(phase)
        target_y = 150 * np.cos(phase)
        target_z = -420 + 20 * np.sin(phase)

    if trajectory_type == "star":
        actual_x = 120 * np.sin(lag_phase) + 25 * np.sin(5 * lag_phase)
        actual_y = 120 * np.cos(lag_phase) - 25 * np.cos(5 * lag_phase)
        actual_z = -420 + 18 * np.sin(2 * lag_phase)
    else:
        actual_x = 150 * np.sin(lag_phase)
        actual_y = 150 * np.cos(lag_phase)
        actual_z = -420 + 20 * np.sin(lag_phase)

    load_bias = load_kg * 1.4
    actual_x = actual_x + rng.normal(0, noise_xy, time.shape) + load_bias
    actual_y = actual_y + rng.normal(0, noise_xy, time.shape) - load_bias * 0.7
    actual_z = actual_z + rng.normal(0, noise_z, time.shape) + load_bias * 0.3

    df = pd.DataFrame(
        {
            "experiment_id": experiment_id,
            "algorithm": algorithm,
            "trajectory_type": trajectory_type,
            "load_kg": load_kg,
            "time": time,
            "target_x": target_x,
            "target_y": target_y,
            "target_z": target_z,
            "actual_x": actual_x,
            "actual_y": actual_y,
            "actual_z": actual_z,
            "l1_error": rng.normal(0, drive_error_scale, time.shape),
            "l2_error": rng.normal(0, drive_error_scale, time.shape),
            "l3_error": rng.normal(0, drive_error_scale, time.shape),
        }
    )
    df.to_csv(output_path, index=False)


def main() -> None:
    output_dir = PROJECT_ROOT / "data" / "experiment_logs"
    output_dir.mkdir(parents=True, exist_ok=True)

    for filename in GENERATED_SAMPLE_FILES:
        path = output_dir / filename
        if path.exists():
            path.unlink()

    scenarios = [
        ("adrc_spiral_no_load", "ADRC", "spiral", 0.0, 201, 2.2, 1.2, 0.030, 1.8),
        ("chadrc_spiral_no_load", "CHADRC", "spiral", 0.0, 202, 1.5, 0.9, 0.014, 1.1),
        ("adrc_spiral_1kg", "ADRC", "spiral", 1.0, 203, 3.0, 1.6, 0.046, 2.3),
        ("chadrc_spiral_1kg", "CHADRC", "spiral", 1.0, 204, 2.0, 1.2, 0.025, 1.6),
        ("adrc_star_no_load", "ADRC", "star", 0.0, 205, 3.2, 1.5, 0.050, 2.0),
        ("chadrc_star_no_load", "CHADRC", "star", 0.0, 206, 2.4, 1.2, 0.028, 1.4),
        ("adrc_star_1kg", "ADRC", "star", 1.0, 207, 4.0, 2.0, 0.065, 2.7),
        ("chadrc_star_1kg", "CHADRC", "star", 1.0, 208, 3.0, 1.5, 0.040, 1.9),
    ]

    for experiment_id, algorithm, trajectory, load_kg, seed, noise_xy, noise_z, lag_s, drive_error_scale in scenarios:
        path = output_dir / f"{experiment_id}.csv"
        make_log(
            path,
            experiment_id,
            algorithm,
            trajectory,
            load_kg,
            seed,
            noise_xy,
            noise_z,
            lag_s,
            drive_error_scale,
        )
        print(f"Saved sample batch log to {path}")


if __name__ == "__main__":
    main()
