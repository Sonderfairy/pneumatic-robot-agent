# RAG Notes

## Why RAG?

用于让 Agent 基于论文、实验平台文档和控制算法笔记回答问题，而不是凭空回答。

## Current Version

- 使用本地 TF-IDF 检索
- `--no-llm` 模式不调用 LLM
- 默认查询模式会把 top-k chunks 发给 LLM 生成带引用回答
- 不上传论文
- 返回 source/page/chunk_id/score
- 使用 `scripts/inspect_pdf_text.py` 检查 PDF 文本提取质量
- 对 CHADRC、ADRC、RMSE、比例阀、位移传感器等领域词做 query expansion

## LLM Answering

`scripts/query_paper_rag.py` 默认会调用 LLM，但只发送检索到的 top-k chunks，不会发送整篇论文。回答必须包含 Answer、Evidence、Limitations 和 Retrieved Chunks，并且如果检索片段不足，需要明确说明信息不足。

LLM 回答会缓存在 `data/rag_cache/`，缓存键由 question、model_name、chunk_id 和 score 生成。缓存只保存最终回答，不保存 API key。如果 Gemini 返回 429 / RESOURCE_EXHAUSTED / quota 错误，脚本会自动降级输出本地检索片段。

纯本地检索命令：

```bash
python scripts/query_paper_rag.py "CHADRC 控制方法解决了哪些问题？" --no-llm
```

## Research Assistant Agent

`scripts/run_research_agent.py` 是第一版确定性研究辅助 workflow。它会先检索论文 top-k chunks，再读取批量实验结果、ADRC / CHADRC 对比表和 Safety Checker 报告，最后生成 `reports/research_agent_report.md`。

本地材料汇总模式不调用 LLM：

```bash
python scripts/run_research_agent.py --no-llm
```

默认模式会调用 LLM 生成综合研究报告，但只能基于检索片段和本地报告回答。报告必须区分论文支持的结论、当前模拟/实验数据支持的结论，以及仍需真实实验验证的部分。任何真实硬件实验都不能由 LLM 直接控制，必须先经过 Safety Checker 和人工确认。

## Privacy

- `data/papers/*.pdf` 不提交 Git
- `data/rag_index/` 不提交 Git
- `data/rag_cache/` 不提交 Git
- 未公开论文不上传外部服务
- 私有公式笔记 `data/papers/control_formula_notes.md` 不提交 Git

## Next Steps

- 增加 LLM 基于检索片段回答
- 增加引用格式
- 增加论文知识问答报告
- 后续可升级到 Chroma / FAISS / embedding 模型

## Formula Notes

复杂公式、上下标和矩阵符号在 PDF 文本提取中可能乱码。建议复制 `data/papers/control_formula_notes.template.md` 为 `data/papers/control_formula_notes.md`，手动整理 RMSE、eRMS、eAvg、ADRC 和 CHADRC 的关键公式。
