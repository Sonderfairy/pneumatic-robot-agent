from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .io_utils import write_markdown


def build_rag_context(results: list[dict], max_total_chars: int = 8000) -> str:
    """Build a bounded context string from retrieval results."""

    blocks: list[str] = []
    total_chars = 0
    for index, result in enumerate(results, start=1):
        header = "\n".join(
            [
                f"[Chunk {index}]",
                f"source: {result['source']}",
                f"page: {result['page']}",
                f"chunk_id: {result['chunk_id']}",
                f"score: {float(result['score']):.4f}",
                "text:",
            ]
        )
        text_budget = max_total_chars - total_chars - len(header) - 2
        if text_budget <= 0:
            break
        text = str(result["text"])
        if len(text) > text_budget:
            text = text[:text_budget] + "..."
        block = header + "\n" + text
        blocks.append(block)
        total_chars += len(block)
        if total_chars >= max_total_chars:
            break
    return "\n\n".join(blocks)


def build_rag_prompt(question: str, context: str) -> str:
    return f"""你是气动平移机器人控制论文问答助手。

你只能基于给定的论文片段回答问题。
如果片段中没有足够信息，必须明确说：
“当前检索片段中没有足够信息回答该问题。”

禁止：
- 不要编造论文没有提供的信息。
- 不要补充常识作为论文结论。
- 不要声称已经阅读整篇论文。
- 不要把公式乱码当作可靠公式。
- 不要根据常识补全缺失的平方、开方、上下标或矩阵符号。
- 如果公式在 PDF 提取文本中不完整，只能说明“片段中的公式不完整/可能乱码，需要查看原论文对应页确认”，不要自行还原公式。
- 不要输出没有依据的结论。

回答质量要求：
- 先总结，再引用。
- 把多个 chunk 的信息合并，不要只复制片段。
- 明确区分“论文片段明确说了什么”和“当前片段没有提供什么”。
- 对气动系统问题，优先关注气体可压缩性、非线性摩擦、气动延迟、多轴耦合、负载扰动、高速高精度轨迹跟踪。
- 对控制方法问题，优先关注 ADRC、CHADRC、扩张状态观测器、扰动估计与补偿、分层控制结构。
- 对实验平台问题，优先关注气动平移机器人本体、气缸、比例阀、位移传感器、控制器，以及片段中出现的 LabVIEW / cRIO / FPGA。
- 对评价指标问题，优先关注 RMSE、eRMS、eAvg、末端误差、驱动臂误差。
- 如果检索片段里没有公式，不要强行写公式。
- 如果检索片段中的公式缺少符号或明显乱码，不要根据通用定义补全；只描述片段中可确认的指标名称、用途和变量含义。

回答必须包含以下结构：

# Answer

用中文直接回答用户问题。
要求：
- 先给 2-4 句总结性结论。
- 再用分点方式展开。
- 如果是控制算法问题，要说明：
  1. 要解决的问题
  2. 方法的核心思路
  3. 实验或项目意义
- 如果是实验平台问题，要说明：
  1. 硬件组成
  2. 信号流或控制流程
  3. 与实验日志分析的关系
- 如果是评价指标问题，要说明：
  1. 指标名称
  2. 指标含义
  3. 是否能从片段中得到公式
  4. 如果公式乱码或不完整，要明确说明

# Evidence

列出支撑答案的引用，格式：

- [source: 文件名, page: 页码, chunk: chunk_id]

# Limitations

说明当前回答限制，例如：
- 检索片段没有提供完整公式
- PDF 公式提取可能存在乱码
- 需要查看原论文对应页确认细节

# Retrieved Chunks

只列出 top-k 的 source/page/score/chunk_id，不要重复输出全文。

用户问题：
{question}

论文片段：
{context}
"""


def answer_with_llm(
    question: str,
    results: list[dict],
    llm,
    max_total_chars: int = 8000,
) -> str:
    context = build_rag_context(results, max_total_chars=max_total_chars)
    prompt = build_rag_prompt(question, context)
    response = llm.invoke(prompt)
    return response.content


def make_cache_key(question: str, results: list[dict], model_name: str) -> str:
    payload = {
        "question": question,
        "model_name": model_name,
        "chunks": [
            {
                "chunk_id": result["chunk_id"],
                "score": round(float(result["score"]), 8),
            }
            for result in results
        ],
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_cached_answer(cache_dir: Path, cache_key: str) -> str | None:
    cache_path = cache_dir / f"{cache_key}.md"
    if not cache_path.exists():
        return None
    return cache_path.read_text(encoding="utf-8-sig")


def save_cached_answer(cache_dir: Path, cache_key: str, answer: str) -> None:
    write_markdown(cache_dir / f"{cache_key}.md", answer)
