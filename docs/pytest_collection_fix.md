# Pytest Collection and Import Fix

Audit date: 2026-07-28  
Repository root: `C:\Users\Felicity\Agent_Projects\pneumatic-robot-agent`

## Audit result

### Root cause

Two independent issues produced the reported failures:

1. The repository had no `pyproject.toml`, `pytest.ini`, `setup.cfg`, or `tox.ini` pytest configuration. Running pytest from `C:\Users\Felicity\Agent_Projects` therefore made the parent directory the discovery scope. Pytest recursively found tests in both `pneumatic-robot-agent` and the separate `pneumatic-robot-agent-private` sibling. Their identical test module names could then collide in Python's import cache and produce `import file mismatch` errors.
2. `tests/test_app_streamlit.py` imports `scripts.app_streamlit`, but `scripts/` had no `__init__.py`. In addition, when Python/pytest was launched from the parent directory, the current repository root was not reliably on `sys.path`. Thus `scripts` was neither a regular package nor discoverable from that launch context, causing `ModuleNotFoundError: No module named 'scripts'`.

The sibling `pneumatic-robot-agent-private` is not part of this repair and must not be modified. A configuration inside this repository governs runs rooted here; it cannot and should not install a global rule in the parent directory. The reliable entry points are therefore a root-local `python -m pytest` run and a repository-bound PowerShell runner that can be called from any directory.

### Current directory structure and layout

This is a conventional project-root layout, not a `src/` layout:

- `autolab_agent/` is the regular application package and already has `__init__.py`.
- `scripts/` contains CLI/application entry points and initially had no `__init__.py`.
- `tests/` contains all formal pytest tests and has no need to be an import package.
- `scripts/app_streamlit.py` is imported by `tests/test_app_streamlit.py`.
- `scripts/llm_smoke_test.py` is a manual live-LLM connectivity script, not a pytest test.

No repository-level pytest configuration or root `conftest.py` existed at audit time. Existing test files are the ten `tests/test_*.py` modules plus the confusingly named `scripts/llm_smoke_test.py`.

### Why pytest collected the wrong files

With no local discovery boundary, a pytest run in the parent directory recursively traversed both sibling repositories. Pytest's default file patterns also include `*_test.py`, so the manually executable `scripts/llm_smoke_test.py` was eligible for collection even though it contains no pytest cases. During collection it imports live-LLM dependencies and could fail for unrelated dependency/configuration reasons.

### Why the `scripts` import failed

`tests/test_app_streamlit.py` uses the valid intended import `import scripts.app_streamlit as app_streamlit`, but the directory was only an implicit namespace package. The project root was available when launching from the repository in many environments, yet it was not guaranteed when launch/root discovery began one directory above. The robust local solution is both:

- make `scripts` an explicit, side-effect-free Python package with `scripts/__init__.py`;
- configure pytest's `pythonpath = .` and run with this repository as its root.

`scripts/app_streamlit.py` was inspected. It defines `main()` and calls it only under `if __name__ == "__main__":`; importing the module does not launch Streamlit, access the network, or run a long workflow. No application refactor is required.

### Python, pytest, and cache audit

- PATH `python`: Python 3.12.7 (`D:\Downloads\Python\python.exe`).
- PATH `python -m pytest`: unavailable (`No module named pytest`).
- Project `.venv`: Python 3.10.20; pytest is also currently unavailable there.
- No Python version is declared in project metadata; this repair will not create packaging metadata or force an interpreter change. Python 3.10 or 3.11 remains the recommended target for dependency compatibility.
- Repository-local stale artifacts found before the repair: three `__pycache__` directories, 22 `.pyc` files, and one `.pytest_cache` directory. They are ignored by Git.

### Planned changes

- Add the single pytest configuration source `pytest.ini` with `testpaths=tests`, `python_files=test_*.py`, importlib mode, local root `pythonpath`, and ignored cache/build/virtual-environment directories.
- Add a minimal `scripts/__init__.py` with no side effects.
- Rename the manual live-LLM script to `scripts/llm_smoke.py`; retain its behavior and remove the pytest-like filename.
- Add `scripts/clean_test_cache.ps1`, restricted to this repository after validating its resolved root.
- Add `scripts/run_tests.ps1`, which resolves and enters its own repository, prints versions, runs collection, then runs the suite while preserving real failure codes.
- Update README test instructions and explain why launching pytest from the shared parent is wrong.

These changes affect test discovery, module packaging, manual-script naming, and documentation only. They do not alter Paper RAG, LangGraph, log analysis, Safety Checker, Streamlit rendering, LLM behavior, or any hardware boundary.

## Implementation result

### Files added

- `pytest.ini`: the repository's only pytest configuration source.
- `scripts/__init__.py`: explicit, side-effect-free package marker.
- `scripts/llm_smoke.py`: renamed manual live-LLM connectivity command.
- `scripts/clean_test_cache.ps1`: repository-bounded cache cleanup.
- `scripts/run_tests.ps1`: repository-bounded collection/test runner.
- `docs/pytest_collection_fix.md`: this audit and result record.

### Files modified or removed

- `README.md`: corrected root-local test commands, parent-directory warning, runner/cache commands, and manual LLM smoke command.
- `scripts/llm_smoke_test.py`: removed only as part of the content-preserving rename to `scripts/llm_smoke.py`.

`scripts/app_streamlit.py` and every existing test file remain unchanged.

### Final pytest configuration

```ini
[pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
pythonpath = .
addopts = --import-mode=importlib -ra
norecursedirs =
    .git
    .venv
    venv
    __pycache__
    .pytest_cache
    build
    dist
```

There is no competing pytest configuration in `pyproject.toml`, `setup.cfg`, `tox.ini`, or `conftest.py`.

### Import and smoke-script result

`scripts` is now a normal package. Collection successfully imports `scripts.app_streamlit`; the prior `No module named scripts` error is gone. Importing it does not launch Streamlit because its existing `main()` guard was already correct.

The manual network-dependent smoke script is now `scripts/llm_smoke.py`. It remains opt-in, retains its `.env`/LLM behavior, is outside `tests/`, and no longer matches any pytest filename pattern.

### Verification results

PowerShell syntax parsing:

- `scripts/clean_test_cache.ps1`: passed.
- `scripts/run_tests.ps1`: passed.

Cache-cleaner verification from the parent directory:

- resolved the current repository root correctly;
- removed only this repository's three `__pycache__` directories and root `.pytest_cache`;
- did not inspect or modify `pneumatic-robot-agent-private`;
- exit code: `0`.

Collection verification after cache cleanup, using an already available Python 3.14.4/pytest dependency cache because the PATH interpreter lacks test dependencies:

```text
112 tests collected in 2.62s
exit code: 0
```

All 112 collected items were under this repository's ten `tests/test_*.py` modules. The collection contained no `scripts/llm_smoke_test.py`, no sibling-project path, no `import file mismatch`, and no `No module named scripts`.

Full-suite verification in the same available dependency environment:

```text
112 passed in 3.11s
exit code: 0
```

There are no remaining business-test failures.

### Required-command environment blocker

The exact requested commands were also run with the current PATH interpreter:

```text
python --version
Python 3.12.7

python -m pytest --collect-only -q
D:\Downloads\Python\python.exe: No module named pytest
exit code: 1

python -m pytest -q
D:\Downloads\Python\python.exe: No module named pytest
exit code: 1
```

This is a dependency/interpreter-environment failure before pytest starts, not a collection failure or a business-logic failure. The project's `.venv` is Python 3.10.20 but currently has neither pip nor pytest. An online install with both pip and uv was attempted; the configured local proxy did not deliver packages within five minutes, and offline installation reported a missing SciPy wheel for Python 3.12. No test was skipped, marked xfail, deleted, or weakened.

`scripts/run_tests.ps1` was invoked from the parent directory. It correctly changed to this project root, printed Python 3.12.7, detected missing pytest, and returned exit code `1` rather than hiding the failure.

### Next command

In the intended Python 3.10 or 3.11 environment, install the already declared dependencies and then use the stable runner:

```powershell
python -m pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File scripts/run_tests.ps1
```

Do not run bare pytest from `C:\Users\Felicity\Agent_Projects`.
