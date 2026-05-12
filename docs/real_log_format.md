# Real Log Format

This project uses a unified CSV schema for trajectory tracking analysis. Real logs exported from LabVIEW, cRIO, or other acquisition software should be converted into this format before running the existing analysis scripts.

## Unified Columns

```text
time
target_x
target_y
target_z
actual_x
actual_y
actual_z
l1_error
l2_error
l3_error
experiment_id
algorithm
trajectory_type
load_kg
```

Required signal fields:

- `time`
- `target_x`, `target_y`, `target_z`
- `actual_x`, `actual_y`, `actual_z`

Optional drive-arm error fields:

- `l1_error`
- `l2_error`
- `l3_error`

If the drive-arm error fields are missing, the adapter fills them with `NaN` and writes a warning in the conversion report. In that case, drive eRMS should not be treated as reliable until those signals are collected.

## Field Mapping

Raw LabVIEW/cRIO CSV files often use project-specific names. Provide a JSON mapping from unified field names to raw column names:

```json
{
  "time": "Time_s",
  "target_x": "X_ref_mm",
  "target_y": "Y_ref_mm",
  "target_z": "Z_ref_mm",
  "actual_x": "X_meas_mm",
  "actual_y": "Y_meas_mm",
  "actual_z": "Z_meas_mm",
  "l1_error": "Arm1_Error_mm",
  "l2_error": "Arm2_Error_mm",
  "l3_error": "Arm3_Error_mm"
}
```

Metadata can be supplied through command-line arguments:

```bash
python scripts/convert_real_log.py data/real_logs/raw_labview_log.csv \
  --mapping data/real_logs/field_mapping.json \
  --output data/experiment_logs/real_spiral_chadrc_1kg.csv \
  --experiment-id real_spiral_chadrc_1kg \
  --algorithm CHADRC \
  --trajectory-type spiral \
  --load-kg 1.0
```

## Outputs

The adapter creates:

- unified CSV, usually under `data/experiment_logs/`
- conversion report at `reports/real_log_conversion_report.md`

The converted CSV can then be used by:

```bash
python scripts/batch_analyze_logs.py
```

## Privacy

`data/real_logs/` is ignored by Git. Keep raw real experiment data local unless it has been reviewed and approved for sharing.

This adapter is for offline data conversion only. It does not control real hardware.
