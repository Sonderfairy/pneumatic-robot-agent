from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    rng = np.random.default_rng(42)
    output_path = PROJECT_ROOT / "data" / "sample_trajectory_log.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    time = np.linspace(0, 4, 401)
    phase = 2 * np.pi * time / 4

    target_x = 150 * np.sin(phase)
    target_y = 150 * np.cos(phase)
    target_z = -420 + 20 * np.sin(phase)

    actual_x = target_x + rng.normal(0, 2.0, size=time.shape)
    actual_y = target_y + rng.normal(0, 2.0, size=time.shape)
    actual_z = target_z + rng.normal(0, 1.2, size=time.shape)

    df = pd.DataFrame(
        {
            "time": time,
            "target_x": target_x,
            "target_y": target_y,
            "target_z": target_z,
            "actual_x": actual_x,
            "actual_y": actual_y,
            "actual_z": actual_z,
            "l1_error": rng.normal(0, 1.5, size=time.shape),
            "l2_error": rng.normal(0, 1.5, size=time.shape),
            "l3_error": rng.normal(0, 1.5, size=time.shape),
        }
    )

    df.to_csv(output_path, index=False)
    print(f"Saved sample trajectory log to {output_path}")


if __name__ == "__main__":
    main()
