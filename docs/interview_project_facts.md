# Interview Project Facts

Use this file as an interview-safe facts sheet. It separates implemented code facts from design-only or roadmap claims.

## 1. Can Clearly Say Implemented

- Local Paper RAG is implemented for PDF/Markdown files using PyMuPDF for PDFs, Markdown text loading, character-overlap chunks, and sklearn TF-IDF retrieval.
- RAG retrieval returns `rank`, `source`, `page`, `score`, `chunk_id`, and `text`; LangGraph final reports display source/page/score/chunk_id metadata.
- Offline trajectory metrics are implemented: RMSE per axis, drive eRMS when drive error columns are available, end-effector eAvg, max Euclidean error, and max-error timestamp.
- Offline trajectory log validation is implemented for core columns, non-numeric values, NaN/Inf, and strictly increasing time.
- Batch analysis over CSV logs is implemented for ADRC/CHADRC comparisons grouped by `trajectory_type` and `load_kg`.
- An offline raw-log adapter exists to map LabVIEW/cRIO-like CSV column names into the unified CSV schema.
- Safety Checker is implemented as deterministic config review with `danger` and `warning` issues plus `is_safe` and `requires_human_approval`.
- LangGraph workflow is implemented with explicit linear nodes for prerequisites, classification, retrieval, context loading, evidence quality, report generation, and saving.
- no-LLM mode is implemented and tested.
- Behavior Eval can evaluate the LangGraph backend and currently passes `39/39` in the audited run.

## 2. Say Prototype Or Partial Implementation

- PDF RAG support: extraction exists, but direct unit tests focus on Markdown chunks and TF-IDF behavior.
- Real-log support: there is an offline adapter and schema mapping, but no live hardware ingestion.
- Schema validation: core signal quality is checked before metrics are computed, and optional drive errors are marked unavailable when they are missing or invalid.
- Safety Checker integration with LangGraph: LangGraph reads the saved safety report as evidence; it does not run the checker live inside the graph.
- Evidence quality: the graph labels missing paper/batch/safety evidence, but does not branch conditionally based on that label.
- LLM mode: optional path exists through `ChatOpenAI`, but current reliable demo path is no-LLM.

## 3. Cannot Say Implemented

- Do not say the project controls valves, cylinders, cRIO, LabVIEW, or any real hardware.
- Do not say RL parameter optimization is implemented.
- Do not say there is a real controller parameter schema for RL tuning.
- Do not say Safety Checker danger stops LangGraph execution.
- Do not say conditional edges/checkpoints/human-in-the-loop approval are implemented.
- Do not say the RAG system uses embeddings, a vector database, reranking, or a Chinese tokenizer.
- Do not say real LabVIEW/cRIO streaming integration exists.
- Do not say metric units are confirmed by a real hardware schema; time seconds and error millimeters are project/report assumptions.

## 4. Accurate Paper RAG Answer

Safe answer:

> The Paper RAG module builds a local TF-IDF index from PDFs and Markdown notes under `data/papers`. PDFs are parsed with PyMuPDF (`fitz`), Markdown is read as UTF-8 text, and text is split into character chunks of 900 characters with 150-character overlap. Retrieval uses sklearn `TfidfVectorizer` with `analyzer="char_wb"`, 2-5 character n-grams, `max_features=80000`, and `sublinear_tf=True`. It does not use a Chinese tokenizer or embedding database. Results include source, page, chunk_id, score, and text, and LangGraph reports show the metadata.

Key files to cite:

- `scripts/build_paper_index.py::main`, lines 18-51
- `autolab_agent/paper_rag.py::extract_pdf_chunks`, lines 94-124
- `autolab_agent/paper_rag.py::extract_markdown_chunks`, lines 127-148
- `autolab_agent/paper_rag.py::build_tfidf_index`, lines 179-196
- `autolab_agent/paper_rag.py::retrieve`, lines 222-249
- `autolab_agent/research_graph.py::_format_rag_metadata`, lines 749-764

Important caveat:

- The current `InconsistentVersionWarning` comes from loading persisted sklearn `1.8.0` TF-IDF estimators under sklearn `1.9.0`.

## 5. Accurate Log Analysis Answer

Safe answer:

> The log analysis is offline CSV analysis. Core metric columns are `time`, `target_x/y/z`, and `actual_x/y/z`; `l1_error`, `l2_error`, and `l3_error` are optional drive-error columns used for drive eRMS. The validator rejects empty logs, missing or non-numeric core fields, NaN/Inf in core fields, invalid timestamps, and non-strictly-increasing time. RMSE is computed per axis as `sqrt(mean((target - actual)^2))`. Drive eRMS is `sqrt(mean((l1_error^2 + l2_error^2 + l3_error^2) / 3))` when those optional columns are valid; otherwise it is marked unavailable. End-effector eAvg is the mean Euclidean xyz error. Batch comparison groups by trajectory type and load, then compares ADRC and CHADRC eAvg.

Key files to cite:

- `autolab_agent/trajectory_metrics.py::validate_trajectory_log`, lines 53-125
- `autolab_agent/trajectory_metrics.py::compute_metrics`, lines 128-164
- `autolab_agent/batch_analyzer.py::analyze_log_file`, lines 55-85
- `autolab_agent/batch_analyzer.py::build_algorithm_comparison`, lines 109-159
- `autolab_agent/log_adapter.py::convert_dataframe`, lines 52-98
- `scripts/analyze_trajectory_log.py::main`, lines 20-80
- `scripts/batch_analyze_logs.py::main`, lines 44-82

Important caveat:

- Units are still report conventions or sample-log assumptions, not values proven by a formal data schema.

## 6. Accurate Safety Checker Answer

Safe answer:

> The Safety Checker is a deterministic config review tool. It reads `data/sample_experiment_config.json`, checks selected fields such as air pressure, valve voltage bounds, cylinder stroke bounds, trajectory speed, z workspace bounds, and human approval, then returns `SafetyCheckResult(is_safe, requires_human_approval, issues)`. It never sends hardware commands. LangGraph currently loads the saved safety report as context; it does not stop execution automatically on danger.

Key files to cite:

- `autolab_agent/safety_checker.py::SafetyIssue`, lines 7-11
- `autolab_agent/safety_checker.py::SafetyCheckResult`, lines 14-18
- `autolab_agent/safety_checker.py::check_experiment_config`, lines 57-192
- `scripts/check_experiment_config.py::main`, lines 77-88
- `data/sample_experiment_config.json`, lines 1-23
- `autolab_agent/research_graph.py::load_safety_context_node`, lines 125-132

Important caveat:

- README says workspace bounds; current code checks z bounds only, not x/y bounds.

## 7. LangGraph Nodes And IO

| Node | Input fields | Output fields | Function |
|---|---|---|---|
| `check_prerequisites` | `errors`, optional `top_k`, `max_context_chars`, `no_llm`, `output_path` | normalized defaults and missing-path errors | `check_prerequisites_node`, lines 45-63 |
| `classify_question` | `question` | `question_type` | `classify_question_node`, lines 66-68 |
| `retrieve_paper_evidence` | `question`, `top_k` | `rag_results` or retrieval error | `retrieve_paper_evidence_node`, lines 71-83 |
| `load_experiment_context` | `question_type` | `batch_summary`, `algorithm_comparison`, optional trajectory/load analyses | `load_experiment_context_node`, lines 86-122 |
| `load_safety_context` | none beyond state | `safety_report` or missing-report error | `load_safety_context_node`, lines 125-132 |
| `assess_evidence_quality` | `rag_results`, `batch_summary`, `safety_report` | `evidence_quality` | `assess_evidence_quality_node`, lines 135-146 |
| `generate_report` | all evidence fields, `no_llm` | `final_report`, `errors` | `generate_report_node`, lines 149-160 |
| `save_report` | `final_report`, `output_path` | `output_path` | `save_report_node`, lines 719-722 |

Edges are linear:

`START -> check_prerequisites -> classify_question -> retrieve_paper_evidence -> load_experiment_context -> load_safety_context -> assess_evidence_quality -> generate_report -> save_report -> END`.

There are no conditional edges in the current graph.

## 8. Resume Claim Mapping

| Resume wording | Code fact | Safer interview wording |
|---|---|---|
| "Built a RAG system for robotics papers." | Local PDF/Markdown extraction plus char n-gram TF-IDF retrieval. | "Built a local TF-IDF Paper RAG prototype with PDF/Markdown parsing and citation metadata." |
| "Used LangGraph for research agent orchestration." | Linear StateGraph with explicit nodes and fallback report generation. | "Implemented a LangGraph no-LLM workflow with explicit retrieval, context loading, evidence assessment, and report nodes." |
| "Integrated Safety Checker." | Graph loads a saved safety report; checker itself is an external deterministic script/function. | "Integrated Safety Checker outputs into reports; the checker runs deterministically outside the graph." |
| "Supports real experiment logs." | Offline CSV schema plus raw CSV adapter; no live hardware. | "Supports offline conversion and analysis of LabVIEW/cRIO-like CSV exports." |
| "Compares ADRC and CHADRC." | Batch CSV grouped by trajectory/load compares eAvg. | "Compares ADRC/CHADRC offline batch results under matched trajectory/load conditions." |
| "Prevents unsafe experiments." | Detects configured danger/warning issues; does not enforce hardware interlock or graph stop. | "Provides deterministic pre-check reports and requires human confirmation; it is not a hardware interlock." |
| "RL tuning." | Design document only; no code. | "Designed a future offline RL tuning architecture; not implemented yet." |
| "LLM assistant." | Optional `ChatOpenAI` path exists; no-LLM path is tested and reliable. | "Built a no-LLM deterministic research assistant with optional LLM report generation." |

## 9. Ten Core Functions To Open Before Interview

1. `autolab_agent.paper_rag.split_text`, lines 65-91
2. `autolab_agent.paper_rag.extract_pdf_chunks`, lines 94-124
3. `autolab_agent.paper_rag.build_tfidf_index`, lines 179-196
4. `autolab_agent.paper_rag.retrieve`, lines 222-249
5. `autolab_agent.trajectory_metrics.compute_metrics`, lines 42-71
6. `autolab_agent.batch_analyzer.build_algorithm_comparison`, lines 109-159
7. `autolab_agent.log_adapter.convert_dataframe`, lines 52-98
8. `autolab_agent.safety_checker.check_experiment_config`, lines 57-192
9. `autolab_agent.research_agent.classify_research_question`, lines 8-192
10. `autolab_agent.research_graph.build_research_graph`, lines 725-746

## Commands And Latest Results

| Command | Latest observed result |
|---|---|
| `python -m pytest -q` | Failed because PATH `python` is Microsoft Store placeholder. |
| `.\.venv\Scripts\python.exe -m pytest -q` | `94 passed in 2.74s`. |
| `python scripts/run_research_agent_eval.py --backend research_graph` | Not runnable through PATH `python` for the same reason. |
| `.\.venv\Scripts\python.exe scripts\run_research_agent_eval.py --backend research_graph` | `39/39 passed, pass rate = 100.0%`; emitted sklearn 1.8.0 vs 1.9.0 index warnings. |

## Still Unconfirmed

- Direct PDF extraction behavior is not unit-tested with a real PDF fixture.
- Exact provenance for each hard-coded Safety Checker threshold is not encoded as a schema or citation in the source.
- Sampling frequency and physical units are still not validated by a formal schema.
- LLM mode depends on local `.env` and external API availability; no successful LLM run was required for this audit.
- No RL implementation exists to audit beyond the design document.
