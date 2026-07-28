# Migration Audit

Audit date: 2026-07-28  
Baseline branch: `course-mindie-rag`  
Baseline commit: `55e4083` (`feat: finalize Streamlit interview demo`)  
Initial worktree state: clean

This document records the repository state before the MindIE/FAISS course migration. The baseline commit is the recoverable backup for every pre-existing tracked file. Private PDFs, generated indexes, caches, real logs, and secrets remain outside Git.

## 1. Current directory structure

- `autolab_agent/`: the existing Python package for Paper RAG, deterministic log analysis, Safety Checker, the research assistant, and the LangGraph workflow.
- `scripts/`: CLI entry points for corpus/index preparation, RAG queries, log analysis, Safety Checker, Streamlit, research-agent runs, and behavior evaluation.
- `tests/`: pytest regression tests for all existing package areas.
- `data/papers/`: local PDF/Markdown inputs. PDFs and private notes are ignored by Git.
- `data/rag_index/` and `data/rag_cache/`: generated local TF-IDF index/cache, ignored by Git.
- `data/experiment_logs/`: existing desensitized/demo offline CSV inputs.
- `reports/` and `outputs/`: generated reports and figures, ignored except `.gitkeep`.
- `docs/`: implementation, design, safety, log-format, RAG, and RL design-only notes.
- `assets/`: existing demonstration screenshots.

There is no `pyproject.toml`, `setup.py`, or Conda environment file. Dependency management currently uses `requirements.txt`.

## 2. Current entry files and commands

- `scripts/build_paper_index.py`: parse `data/papers/*.pdf` and `*.md`, back up the existing local index, and build TF-IDF artifacts.
- `scripts/query_paper_rag.py`: retrieve Paper RAG evidence and optionally call an OpenAI-compatible LangChain client.
- `scripts/run_research_graph.py`: invoke the existing LangGraph workflow; `--no-llm` is the stable local path.
- `scripts/app_streamlit.py`: local Streamlit demonstration UI.
- `scripts/run_rag_retrieval_eval.py`: legacy retrieval keyword evaluation.
- `scripts/run_research_agent_eval.py`: existing behavior evaluation.
- `scripts/check_experiment_config.py`, `scripts/analyze_trajectory_log.py`, and `scripts/batch_analyze_logs.py`: deterministic safety/log workflows.
- Test command: `python -m pytest -q` (README also documents `pytest`).

## 3. Current LangGraph state, nodes, and edges

`autolab_agent/research_graph.py` defines `ResearchGraphState`. Existing fields cover question/type, Paper RAG results, batch and safety context, evidence quality, report output, and errors, but do not yet contain the full course RAG latency/backend/trace contract.

Existing graph:

```text
START
  -> check_prerequisites
  -> classify_question
  -> retrieve_paper_evidence
  -> load_experiment_context
  -> load_safety_context
  -> assess_evidence_quality
  -> generate_report OR safety_stop
  -> save_report
  -> END
```

The safety route is deterministic and fail-closed. The migration should preserve this graph for backward compatibility and add a focused RAG graph with the required explicit nodes: classify, retrieve, validate, generate, format citations, finalize.

## 4. Current LLM call locations

- `autolab_agent/rag_answerer.py`: calls an injected LangChain-style object's `invoke` method.
- `autolab_agent/research_agent.py`: calls an injected LLM object's `invoke` method.
- `autolab_agent/research_graph.py`: constructs `ChatOpenAI` from `OPENAI_*`/`MODEL_NAME` and invokes it.
- `scripts/query_paper_rag.py`, `scripts/run_research_agent.py`, `scripts/llm_smoke.py` (renamed from `llm_smoke_test.py` during the pytest collection repair), `scripts/agent_analyze_log.py`, and `scripts/deepagents_data_demo.py`: construct `ChatOpenAI` directly.

There is no common response schema or MindIE REST client. The migration must introduce a unified client/factory without breaking injected legacy clients or `--no-llm` behavior.

## 5. Current document parsing and chunking

`autolab_agent/paper_rag.py` provides:

- PyMuPDF (`fitz`) PDF extraction, page by page, with real one-based PDF page numbers.
- UTF-8 Markdown extraction.
- text normalization and overlapping character chunks (default 900 characters, 150 overlap).
- JSONL chunk persistence.

TXT is not currently supported. Markdown currently assigns a synthetic page `1`, which must be corrected to `null` in the new schema. Parsing errors are currently handled per calling script rather than through a corpus-wide error summary.

## 6. Current TF-IDF retrieval

`autolab_agent/paper_rag.py` uses `TfidfVectorizer` with Chinese-friendly character n-grams (`char_wb`, 2-5), a sparse normalized matrix, query expansion, inner-product ranking, persisted joblib/NPZ artifacts, and strict sklearn/schema metadata checks before loading. This is the baseline to retain and adapt behind a common Retriever interface.

## 7. Current source/page/chunk_id metadata

The legacy immutable `DocumentChunk` fields are `chunk_id`, `source`, `page`, and `text`.

- PDF page is a real parsed one-based page.
- Legacy Markdown page is incorrectly synthesized as `1`.
- Chunk IDs are deterministic names such as `<stem>_p<page>_c<index>`.
- Retrieval results add `rank` and `score`.

The new schema must compatibly add `section`, `document_id`, character offsets, and free-form metadata, allow `page=None`, and preserve stable IDs.

## 8. Current log-analysis tools

- `trajectory_metrics.py` computes deterministic RMSE/eRMS/eAvg/max-error results and validates numeric/time-series data.
- `log_adapter.py` converts explicitly offline logs to the expected schema.
- `batch_analyzer.py` analyzes CSV batches and produces comparisons/reports.
- Associated scripts generate/read offline sample data only.

These tools do not actuate hardware and must be retained unchanged unless an adapter is required.

## 9. Current Safety Checker

`autolab_agent/safety_checker.py` deterministically evaluates only fields present in `data/sample_experiment_config.json`: air pressure, valve voltage range, cylinder stroke, trajectory speed, z workspace bounds, and human-approval requirement. It returns structured danger/warning issues. These are safety-review fields, not a real controller-tuning schema. No new controller fields, physical limits, or actuation path may be invented.

## 10. Current Behavior Eval and pytest

- Behavior cases live in `data/research_agent_eval_questions.example.jsonl` and cover routing, required/forbidden focus, and expected report sections.
- Retrieval cases live in `data/rag_eval_questions.example.jsonl`.
- `autolab_agent/research_agent_eval.py` and `scripts/run_research_agent_eval.py` implement deterministic checks.
- Existing pytest coverage spans Paper RAG, RAG prompting/cache, LangGraph, safety routing, behavior evaluation, Streamlit, batch/log analysis, and trajectory metrics.

All old tests and behavior-eval inputs must remain. New tests will cover the extended chunk schema, retrievers, citations, MindIE error semantics, focused RAG graph, metrics, and no-fake-success behavior.

## 11. Reuse, modification, and additions

Direct reuse:

- legacy TF-IDF extraction/retrieval semantics and query expansion;
- deterministic Safety Checker and offline log calculations;
- behavior evaluation and old LangGraph/Streamlit workflows;
- privacy rules and generated-artifact locations.

Compatible modification:

- extend chunk schema while accepting legacy JSONL;
- expose TF-IDF through a common interface;
- route new RAG generation through a unified LLM factory;
- extend configuration/docs/dependencies and exports.

New components:

- typed configuration, corpus ingestion, FAISS/hybrid retrieval, citation validation;
- mock/existing/MindIE LLM clients;
- focused controlled RAG LangGraph;
- reproducible RAG evaluation, Gradio UI, MindIE probe, Ascend one-hour scripts, packaging, and course docs.

## 12. Breaking-change risks

- Changing Markdown `page=1` globally would break legacy tests/indexes; the new schema must be introduced compatibly.
- Existing indexes are sklearn-version pinned and ignored by Git; loaders must fail clearly instead of pretending another backend succeeded.
- FAISS and sentence-transformers may be absent in the minimal CPU environment; optional imports must fail explicitly and TF-IDF fallback must be opt-in.
- Direct replacement of LangChain clients could break old injected-LLM tests and Gemini workflows; adapters are required.
- The repository contains a local ignored thesis PDF and generated artifacts; migration/evaluation must not commit or disclose them.
- Mock generation must never be reported as a successful MindIE run or an official model-accuracy result.
- Safety errors and tool failures must propagate to `failed`/`partial_success`; no answer/report may claim successful hardware execution.
- Ascend scripts must inspect/connect only, must not modify system MindIE/CANN configuration, and must never issue hardware-control commands.
