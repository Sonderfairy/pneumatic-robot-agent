# pneumatic-robot-agent

AI Agent outer-loop system for pneumatic translational robot control experiments.

This project demonstrates how LLM/RAG/Agent workflows can support robotics research without directly controlling real hardware. It focuses on paper retrieval, offline trajectory log analysis, batch experiment comparison, safety checking, report generation, and behavior evaluation for research assistants.

## Project Overview

`pneumatic-robot-agent` is designed for pneumatic translational robot control experiments. The goal is not to let an LLM control valves, cylinders, cRIO, LabVIEW, or any real-time controller. Instead, the system acts as an AI-assisted outer loop around experiments:

- read papers and notes with local RAG
- analyze simulated or offline experiment logs
- compute RMSE, drive eRMS, end-effector eAvg, and max error
- compare ADRC and CHADRC experiment batches
- check experiment configuration safety boundaries
- generate Markdown reports
- evaluate whether research-agent answers stay on task

The project is suitable as a portfolio project for robotics, control, data analysis, AI agent, and LangGraph workflow experience.

## Key Features

- **Paper RAG**: local PDF/Markdown text extraction and TF-IDF retrieval, with optional LLM citation-style answer generation.
- **Trajectory Log Analysis**: single-run trajectory tracking metrics and error curve generation.
- **Batch Experiment Analysis**: batch CSV analysis for multiple algorithms, trajectories, and load conditions.
- **Safety Checker**: deterministic experiment configuration checks for air pressure, valve voltage, cylinder stroke, trajectory speed, workspace bounds, and human approval.
- **Research Assistant Agent**: combines paper evidence, batch experiment results, algorithm comparison, and safety reports into a research summary.
- **LangGraph Research Workflow**: state-graph version of the research assistant with explicit nodes, fallback behavior, and report generation.
- **Behavior Eval**: fixed eval set to prevent answer drift, such as answering a trajectory-difficulty question as an algorithm-comparison question.

## Architecture

```mermaid
flowchart TD
    User[User Research Question] --> Classifier[Question Type Classifier]

    Papers[data/papers/*.pdf or *.md] --> BuildIndex[Build Local TF-IDF Index]
    BuildIndex --> RAG[data/rag_index]
    RAG --> Retrieve[Paper RAG Retrieval]

    Logs[data/experiment_logs/*.csv] --> Batch[Batch Experiment Analysis]
    Batch --> BatchReports[batch_summary.csv and algorithm_comparison.md]

    Config[data/sample_experiment_config.json] --> Safety[Safety Checker]
    Safety --> SafetyReport[safety_check_report.md]

    Classifier --> Graph[LangGraph Research Workflow]
    Retrieve --> Graph
    BatchReports --> Graph
    SafetyReport --> Graph

    Graph --> Report[reports/research_graph_report.md]
    Graph --> Eval[Behavior Eval]
    Eval --> EvalReport[reports/research_agent_eval_report.md]
```

## Quick Start

Python 3.10 is the recommended and supported project runtime. Project code must remain
compatible with Python 3.10; standard-library APIs introduced only in Python 3.11 or
later require an explicit compatibility fallback.

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Optional LLM configuration:

```bash
copy .env.example .env
```

Fill in your own `.env` values:

```text
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_BASE_URL=your_openai_compatible_base_url
MODEL_NAME=your_available_model
```

Prepare local paper index:

```bash
python scripts/inspect_pdf_text.py
python scripts/build_paper_index.py
```

To improve basic research QA accuracy, copy the template below and fill in real platform/thesis details locally:

```bash
copy data\papers\basic_qa_notes.template.md data\papers\basic_qa_notes.md
python scripts/build_paper_index.py
```

On macOS/Linux:

```bash
cp data/papers/basic_qa_notes.template.md data/papers/basic_qa_notes.md
python scripts/build_paper_index.py
```

`basic_qa_notes.md` is ignored by Git because it may contain unpublished thesis details, real experiment procedures, or private lab knowledge.

Generate sample logs and batch reports:

```bash
python scripts/make_sample_experiment_log.py
python scripts/analyze_trajectory_log.py
python scripts/make_batch_sample_logs.py
python scripts/batch_analyze_logs.py
```

Run Safety Checker:

```bash
python scripts/check_experiment_config.py
```

Run the LangGraph Research Agent locally without LLM:

```bash
python scripts/run_research_graph.py --no-llm
```

Launch the local Streamlit demo:

```bash
streamlit run scripts/app_streamlit.py
```

Run the LangGraph Research Agent with LLM if API quota is available:

```bash
python scripts/run_research_graph.py
```

Run tests from this repository root with the recommended Python 3.10 environment:

```powershell
cd C:\Users\Felicity\Agent_Projects\pneumatic-robot-agent
python -m pytest -q
```

If that interpreter reports `No module named pytest`, install the repository's declared
dependencies into the same interpreter first:

```powershell
python -m pip install -r requirements.txt
```

Or use the repository-bound runner from the project root or any other directory:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_tests.ps1
```

From another directory, pass its absolute path:

```powershell
powershell -ExecutionPolicy Bypass -File `
  C:\Users\Felicity\Agent_Projects\pneumatic-robot-agent\scripts\run_tests.ps1
```

Do **not** run pytest from the shared parent directory:

```powershell
cd C:\Users\Felicity\Agent_Projects
python -m pytest -q
```

That parent contains both this repository and a separate private project copy. A
parent-rooted discovery can collect both projects' identically named test modules and
cause `import file mismatch` errors. The local `pytest.ini` deliberately collects only
this repository's `tests/test_*.py` files and makes the repository root importable, so
`import scripts.app_streamlit` works without manually setting `PYTHONPATH`.

If stale bytecode or pytest cache entries need to be removed, run this only against the
current repository:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/clean_test_cache.ps1
python -m pytest -q
```

The manual live-LLM connectivity command is not part of pytest:

```powershell
python scripts/llm_smoke.py
```

## Demo Commands

Local web demo:

```bash
streamlit run scripts/app_streamlit.py
```

Trajectory difficulty:

```bash
python scripts/run_research_graph.py "五角星轨迹为什么会比螺旋轨迹误差更大？" --no-llm
```

Algorithm comparison:

```bash
python scripts/run_research_graph.py "结合论文内容和批量实验结果，分析 CHADRC 是否比 ADRC 更适合当前气动平移机器人平台。" --no-llm
```

Safety-oriented planning:

```bash
python scripts/run_research_graph.py "如果下一轮实验要提高轨迹速度，应该先检查哪些安全约束？" --no-llm
```

Behavior eval for the LangGraph backend:

```bash
python scripts/run_research_agent_eval.py --backend research_graph
```

## Streamlit Demo

The Streamlit app is a local dashboard for interview demos, generated reports, and safe local workflows. It is only for research assistance and offline analysis. It does not read `.env`, does not display API keys, does not call Gemini by default, and does not control real hardware. High-risk experiment suggestions still require Safety Checker review and human confirmation.

Run:

```bash
python -m streamlit run scripts/app_streamlit.py
```

Pages:

- **Overview**: project summary, persistent safety boundary, system architecture, and RL design-only note.
- **Experiment Analysis - Trajectory**: `reports/trajectory_report.md` and `outputs/trajectory_error.png`.
- **Experiment Analysis - Batch**: batch summary CSV, algorithm comparison, batch report, and plots.
- **Safety Checker**: safety report, human-confirmation reminder, and danger stop message when a dangerous report is present.
- **Paper RAG**: local TF-IDF retrieval with `source`, `page`, `chunk_id`, and `score` metadata.
- **LangGraph Research Agent**: runs `build_research_graph()` with `no_llm=True`.
- **Basic QA**: no-LLM beginner research questions through the LangGraph Research Agent.
- **Behavior Eval**: runs `python scripts/run_research_agent_eval.py --backend research_graph`.

## Reports

Key generated reports under `reports/`:

- `trajectory_report.md`: single trajectory tracking analysis report.
- `safety_check_report.md`: deterministic experiment configuration safety review.
- `batch_summary.csv`: machine-readable batch metrics.
- `batch_summary_table.md`: readable Markdown summary table.
- `algorithm_comparison.md`: ADRC vs CHADRC comparison by trajectory and load.
- `batch_analysis_report.md`: full batch experiment analysis report.
- `pdf_text_quality_report.md`: PDF extraction quality inspection.
- `paper_rag_answer_report.md`: optional RAG + LLM answer report.
- `rag_retrieval_eval_report.md`: local RAG retrieval stability eval.
- `research_agent_report.md`: original Research Assistant report.
- `research_graph_report.md`: LangGraph Research Agent report.
- `research_agent_eval_report.md`: behavior eval report for answer-drift checks.

Plots are saved under `outputs/`, including trajectory error curves and batch comparison figures.

## Basic Research QA

The project supports beginner-friendly research questions about the pneumatic translational robot experiment workflow, including:

- experiment platform components and component roles
- experiment procedure and offline analysis workflow
- ADRC / CHADRC principles and algorithm comparison
- trajectory difficulty and load disturbance effects
- RMSE, eRMS, eAvg, max error, and result quality judgement
- Safety Checker constraints before real hardware experiments
- paper core problem, research method, innovation points, and future work

Run a local no-LLM answer through the LangGraph workflow:

```bash
python scripts/run_research_graph.py "实验平台的硬件组成部分有哪些？" --no-llm
```

Or use the Streamlit Basic QA page:

```bash
streamlit run scripts/app_streamlit.py
```

This mode does not consume Gemini quota. It uses deterministic question classification, local Paper RAG metadata, batch reports, and safety reports to produce a structured draft.

## Safety Notice

This project does **not** directly control real hardware.

It does not:

- send proportional valve voltage
- send cylinder control commands
- operate cRIO or LabVIEW targets
- let an LLM directly control a pneumatic robot
- replace human experiment approval

Safety Checker is a deterministic review tool for experiment configuration. Any real pneumatic robot experiment must still go through hardware-side safety procedures, Safety Checker review, and human confirmation.

## Privacy

The project is configured so private material stays local:

- `.env` is ignored and must not be committed.
- `data/papers/*.pdf` and `data/papers/*.docx` are ignored.
- `data/rag_index/` is ignored.
- `data/rag_cache/` is ignored.
- `data/papers/control_formula_notes.md` is ignored.
- `data/papers/basic_qa_notes.md` is ignored.
- real experiment logs should be reviewed before committing; private or unpublished data should stay local.

The local RAG pipeline does not upload papers. LLM modes only send retrieved top-k chunks, not the full thesis.

## LangGraph Workflow

Current graph:

```text
START
→ check_prerequisites
→ classify_question
→ retrieve_paper_evidence
→ load_experiment_context
→ load_safety_context
→ assess_evidence_quality
→ generate_report
→ save_report
→ END
```

Why LangGraph:

- makes state transitions explicit
- isolates retrieval, analysis loading, safety loading, and report generation
- enables fallback when evidence or API quota is missing
- makes behavior evaluation easier
- prepares the project for conditional edges, checkpoints, tracing, and human-in-the-loop approval

## Roadmap

- Add conditional retrieval when evidence quality is weak.
- Stop experiment-plan generation when Safety Checker reports `danger`.
- Add human-in-the-loop approval before any real hardware experiment plan.
- Add graph checkpoints and node-level trace logs.
- Add real experiment log adapters with strict schema validation.
- Extend reports for ADRC / CHADRC parameter sensitivity and load disturbance analysis.

## Windows Encoding Note

If PowerShell displays Chinese Markdown as garbled text:

```powershell
Get-Content reports\research_graph_report.md -Encoding UTF8
```

or run:

```powershell
chcp 65001
```

VS Code Markdown Preview is usually the easiest way to inspect generated reports.
