# Repository Instructions

These rules apply to the whole repository.

## Safety Boundary

- This project must never directly control real hardware.
- Do not send proportional-valve voltage, cylinder commands, cRIO commands, LabVIEW commands, or any other hardware control command from this repository.
- Treat all agent, RAG, LangGraph, analysis, and RL work as an outer-loop research assistant workflow only.
- Real pneumatic robot experiments must require deterministic Safety Checker review and human confirmation.
- Candidate experiment or tuning parameters must pass the deterministic Safety Checker and simulation/offline validation before they can be considered for any real experiment discussion.

## RL And Tuning Work

- RL may run only on synthetic, surrogate, or explicitly offline simulation backends.
- Do not add a hardware backend, live cRIO/LabVIEW backend, live valve backend, or any code path that can actuate a real platform.
- Do not start long-running RL training from online agent runs, Streamlit callbacks, LangGraph report generation, tests, or default scripts.
- RL tests must include a fast smoke mode with small step counts and short runtime.
- Keep current `--no-llm` behavior and existing local workflows backward compatible.

## Parameters And Schemas

- Do not invent real controller parameter names, units, bounds, pneumatic dynamics, or hardware limits.
- If the repository does not contain an actual parameter schema for a controller, example tuning parameters must be clearly marked `demo-only`.
- Use existing deterministic safety fields from `data/sample_experiment_config.json` and `autolab_agent/safety_checker.py` only as safety-review fields, not as proof of a real controller tuning schema.

## Privacy And Artifacts

- Do not commit secrets, `.env` files, API keys, private papers, private thesis notes, raw real logs, non-desensitized experiment logs, or large training artifacts.
- Keep generated indexes, caches, model checkpoints, and training outputs out of Git unless they are tiny, reviewed, and intentionally documented demo artifacts.

## Verification

- After repository modifications, run the existing `pytest` suite whenever a Python test environment is available; if the environment is unavailable, document the exact blocker.
- For documentation-only changes, also run relevant document or format checks when available and avoid implementing RL code.
