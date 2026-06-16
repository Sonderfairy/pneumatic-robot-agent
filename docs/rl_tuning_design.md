# RL Tuning Design

This document is a design proposal only. It does not implement RL code, does not add a simulator, and does not create any path that can control real pneumatic hardware.

## Scope And Safety Boundary

RL tuning in this repository must stay inside the existing outer-loop research assistant boundary. It may propose and evaluate candidate settings only in synthetic, surrogate, or explicitly offline simulation backends. It must never send proportional-valve voltage, cylinder commands, cRIO commands, LabVIEW commands, or any other command to a real platform.

Every candidate that could be discussed for a real experiment must pass:

1. deterministic Safety Checker review through `autolab_agent/safety_checker.py`;
2. offline synthetic/surrogate/simulator validation;
3. human confirmation before any real experiment.

The current repository does not contain a real controller parameter schema. Any example RL parameter names, units, bounds, or dynamics must therefore be marked `demo-only` until a reviewed schema is added.

## Relationship To Existing Modules

The RL module should be an offline tuning layer around existing analysis and reporting code:

| Existing file | Current role | RL tuning relationship |
|---|---|---|
| `autolab_agent/trajectory_metrics.py` | Computes RMSE, drive eRMS, end-effector eAvg, max error, and max error time from offline logs. | Reuse `compute_metrics()` as the canonical metric source for simulated rollouts and offline evaluation. |
| `autolab_agent/batch_analyzer.py` | Analyzes `data/experiment_logs/*.csv` and writes batch reports. | Reuse summary tables and ADRC/CHADRC baseline comparisons for RL evaluation reports. |
| `autolab_agent/log_adapter.py` | Converts raw LabVIEW/cRIO-like CSV exports into the unified offline CSV schema. | Keep as an offline ingestion path only; RL must consume converted logs, not live hardware streams. |
| `autolab_agent/safety_checker.py` | Deterministically checks experiment configuration fields. | Gate candidate scenarios before simulation and before any real-experiment recommendation. |
| `autolab_agent/research_graph.py` | LangGraph workflow for RAG, batch context, safety context, and report generation. | Future graph nodes may summarize precomputed RL tuning results, but must not start long RL training online. |
| `scripts/make_batch_sample_logs.py` | Generates synthetic sample logs for ADRC/CHADRC, spiral/star, and no-load/1kg cases. | Provides the best current basis for an initial synthetic backend. |
| `scripts/batch_analyze_logs.py` | Writes `reports/batch_summary.csv`, `reports/algorithm_comparison.md`, and batch plots. | Should remain the baseline reporting path used after synthetic RL rollouts are converted to CSV. |
| `scripts/check_experiment_config.py` | Runs Safety Checker on `data/sample_experiment_config.json`. | Future RL evaluation should call the same checker before accepting a scenario/candidate pair. |

LangGraph should treat RL outputs as evidence artifacts, similar to `reports/batch_summary.csv` and `reports/algorithm_comparison.md`. The graph may load a completed RL report, compare it with paper evidence and safety context, and produce a no-LLM fallback report. It must not run long training inside `build_research_graph()` or `scripts/run_research_graph.py`.

## Backend Interface Design

The backend interface should be explicit about offline execution. A future implementation can use a Python protocol or abstract base class with concepts like:

| Concept | Purpose |
|---|---|
| `backend_type` | One of `synthetic`, `surrogate`, or `offline_simulator`; never `hardware`. |
| `reset(scenario, candidate)` | Initializes one offline episode with a scenario and candidate parameter set. |
| `step(action)` | Advances the offline model by one time step if the backend is step-based. |
| `run_episode(candidate, scenario)` | Optional batch-style API for static parameter candidates. Returns one rollout without exposing hardware commands. |
| `to_log_dataframe()` | Converts rollout data into the unified columns expected by `compute_metrics()`. |
| `validate_backend()` | Confirms that the backend is offline and contains no hardware command hooks. |

Backend outputs should be ordinary data structures:

- simulated trajectory log with the unified columns from `docs/real_log_format.md`;
- `TrajectoryMetrics` from `autolab_agent/trajectory_metrics.py`;
- safety decision from `check_experiment_config()`;
- metadata showing backend type, scenario id, candidate id, seed, and whether values are `demo-only`.

Any future backend constructor should fail closed if `backend_type` is missing or is not one of the allowed offline types.

## Backend Choice For The Current Repository

The current repository should start with a `synthetic` backend.

Reasons:

- There is no existing physical simulator module in `autolab_agent/` or `scripts/`.
- Existing generated data comes from synthetic scripts such as `scripts/make_sample_experiment_log.py` and `scripts/make_batch_sample_logs.py`.
- Existing metrics and reports already work on synthetic/offline CSV logs.
- A surrogate backend would require enough reviewed, desensitized real logs to fit or validate a model; the repository currently warns that real logs should stay private.
- An offline simulator backend would require a reviewed dynamics model, parameter schema, and validation procedure that are not present in the repository.

The synthetic backend should be deterministic by seed, small by default, and designed for smoke tests. It should not claim physical fidelity.

## State, Action, Reward, Termination, And Truncation

State should be derived only from offline backend data and scenario metadata. It can include:

- normalized trajectory progress;
- current target position and simulated actual position;
- current tracking error components;
- recent aggregate error features;
- scenario metadata such as `trajectory_type` and `load_kg`;
- candidate id and backend metadata.

Action should not be a hardware command. For initial design, actions should represent choosing or adjusting a candidate tuning vector inside the offline backend. Because no real parameter schema exists, example action dimensions must be named `demo-only`, such as `demo_p0`, `demo_p1`, and `demo_p2`, with `demo-only` units and `demo-only` bounds.

Reward should be computed from offline metrics, for example:

- negative end-effector eAvg from `TrajectoryMetrics.e_avg`;
- penalties for high `TrajectoryMetrics.e_rms` and `TrajectoryMetrics.max_error`;
- large penalty for any candidate/scenario rejected by Safety Checker;
- optional smoothness or stability penalties only if a reviewed offline signal exists.

Termination conditions:

- the synthetic trajectory episode reaches its designed horizon;
- the backend marks the simulated trajectory complete;
- the candidate/scenario is invalid under deterministic schema validation.

Truncation conditions:

- smoke-test step limit is reached;
- training or evaluation time budget is reached;
- numeric values become non-finite;
- backend validation fails.

## Parameter Schema And Scenario Schema

Because the repository has no real controller parameter schema, the first schema should separate `demo-only` examples from future reviewed real schemas.

Parameter schema design:

```json
{
  "schema_version": "0.1",
  "schema_kind": "rl_parameter_schema",
  "demo_only": true,
  "controller_family": "demo-only",
  "parameters": [
    {
      "name": "demo_p0",
      "unit": "demo-only",
      "lower": "demo-only",
      "upper": "demo-only",
      "description": "Demo-only synthetic tuning dimension; not a real controller parameter."
    }
  ]
}
```

Before any real controller parameter is added, it must be reviewed against source documentation or lab-approved schema files. The implementation must not infer real names, units, bounds, or dynamics from README examples.

Scenario schema design should connect to files that already exist:

```json
{
  "schema_version": "0.1",
  "schema_kind": "rl_scenario",
  "scenario_id": "demo_spiral_no_load",
  "demo_only": true,
  "backend_type": "synthetic",
  "trajectory_type": "spiral",
  "load_kg": 0.0,
  "safety_config_path": "data/sample_experiment_config.json",
  "log_schema": "docs/real_log_format.md",
  "seed": 201,
  "max_steps": 401
}
```

The Safety Checker should validate the referenced experiment configuration. The scenario schema should not duplicate or invent real hardware limits beyond the fields already checked in `autolab_agent/safety_checker.py`.

## Offline Training, Evaluation, Baselines, And Agent Inference

Offline training:

- runs only through an explicit script, for example `scripts/train_rl_tuning.py`;
- defaults to a fast smoke configuration unless a user passes a deliberate longer offline-training flag;
- writes small reviewed reports by default, not large checkpoints;
- never runs from Streamlit page load, LangGraph report generation, or online agent inference.

Evaluation:

- uses held-out synthetic seeds or future reviewed surrogate scenarios;
- converts rollouts into unified CSV-like data;
- computes metrics through `compute_metrics()`;
- writes a Markdown report and optional CSV summary.

Baseline comparison:

- compares RL candidates against existing ADRC/CHADRC synthetic baselines in `reports/batch_summary.csv` and `reports/algorithm_comparison.md`;
- must distinguish synthetic results from real experiment evidence;
- should report eAvg, eRMS, max error, and Safety Checker status.

Agent inference:

- may read a precomputed RL report and summarize whether a candidate is promising;
- may recommend more offline validation or human review;
- must not start long training, mutate real controller settings, or produce hardware commands.

No-LLM compatibility:

- existing `--no-llm` paths in `scripts/run_research_graph.py` and `autolab_agent/research_graph.py` must remain functional;
- RL evidence loading should have deterministic fallback text when reports are missing.

## Expected File Changes For Future Implementation

Current design-only change:

- `AGENTS.md`
- `docs/rl_tuning_design.md`

Expected future additions:

- `autolab_agent/rl_tuning/__init__.py`
- `autolab_agent/rl_tuning/backends.py`
- `autolab_agent/rl_tuning/schemas.py`
- `autolab_agent/rl_tuning/rewards.py`
- `autolab_agent/rl_tuning/evaluate.py`
- `scripts/train_rl_tuning.py`
- `scripts/evaluate_rl_tuning.py`
- `tests/test_rl_tuning_smoke.py`
- `docs/rl_tuning_design.md`

Expected future modifications:

- `README.md` to document offline RL usage and safety limitations;
- `autolab_agent/research_graph.py` to optionally load precomputed RL reports;
- `scripts/app_streamlit.py` to display precomputed RL reports without launching long training;
- `.gitignore` to exclude RL checkpoints, large rollout datasets, and training artifacts;
- `requirements.txt` only if a selected RL library is actually introduced.

## Risks And Limits

- Synthetic tuning may improve synthetic metrics without improving real hardware behavior.
- The current Safety Checker validates selected configuration fields, not a complete controller parameter schema.
- Existing sample generators are useful for workflow testing but are not a validated pneumatic dynamics model.
- Surrogate models can leak private real-log information if trained on non-desensitized data.
- Long training can be expensive and unsuitable for agent-triggered execution.
- RL reports can be mistaken for real experiment evidence unless they clearly mark backend type and `demo-only` status.

## Acceptance Criteria

Design acceptance:

- RL design states that hardware control is forbidden.
- Backend options are limited to `synthetic`, `surrogate`, and `offline_simulator`.
- Current backend choice is `synthetic`, with a clear reason tied to existing repository files.
- Parameter examples are clearly marked `demo-only`.
- The document names the existing log analysis, Safety Checker, and LangGraph files it would integrate with.

Future implementation acceptance:

- Existing `pytest` passes.
- RL tests include a fast smoke mode.
- No online agent path starts long RL training.
- Candidate parameters pass deterministic Safety Checker review and offline validation.
- Real experiments require human confirmation.
- No secrets, private papers, raw real logs, non-desensitized logs, checkpoints, or large training files are committed.
- Current no-LLM workflows remain backward compatible.
