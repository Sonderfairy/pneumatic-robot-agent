# LangGraph Notes

## Why LangGraph?

The original Research Assistant Agent is a linear script. It works, but the whole process is harder to inspect when retrieval, experiment summaries, safety checks, fallback behavior, and report generation are all handled in one path.

LangGraph turns the workflow into explicit `State`, `Nodes`, and `Edges`. This makes the agent easier to debug, easier to evaluate, and easier to extend with fallback paths and human-in-the-loop approval before any real hardware experiment.

## Current Graph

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

## Run

Local fallback mode, no LLM:

```bash
python scripts/run_research_graph.py --no-llm
python scripts/run_research_graph.py "五角星轨迹为什么会比螺旋轨迹误差更大？" --no-llm
```

LLM mode, if API quota is available:

```bash
python scripts/run_research_graph.py
```

Output:

```text
reports/research_graph_report.md
```

## Behavior Eval

Run the behavior eval set against the LangGraph backend:

```bash
python scripts/run_research_agent_eval.py --backend research_graph
```

This helps catch drift such as answering a trajectory difficulty question as an algorithm-comparison question.

## Future Extensions

- Conditional edge: if paper evidence is insufficient, run another retrieval pass.
- Conditional edge: if Safety Checker reports `danger`, stop experiment-plan generation.
- Human-in-the-loop: wait for manual confirmation before any real hardware experiment.
- Checkpoint: save graph execution state for resume/debugging.
- Trace: record each node's input and output for audit and evaluation.
