from __future__ import annotations

import inspect
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def import_deepagents_objects():
    try:
        from deepagents import create_deep_agent
    except ImportError as exc:
        raise RuntimeError(
            "Could not import create_deep_agent from deepagents. "
            "Please verify that the installed deepagents version provides it."
        ) from exc

    backend_errors: list[Exception] = []
    for module_name in (
        "deepagents.backends",
        "deepagents.backends.local_shell",
        "deepagents.backends.local",
    ):
        try:
            module = __import__(module_name, fromlist=["LocalShellBackend"])
            return create_deep_agent, getattr(module, "LocalShellBackend")
        except (ImportError, AttributeError) as exc:
            backend_errors.append(exc)

    raise RuntimeError(
        "Could not import LocalShellBackend from deepagents. "
        "The deepagents API may have changed; check the installed package version."
    ) from backend_errors[-1]


def build_local_shell_backend(local_shell_backend):
    try:
        return local_shell_backend(root_dir=str(PROJECT_ROOT))
    except TypeError:
        try:
            return local_shell_backend(cwd=str(PROJECT_ROOT))
        except TypeError:
            return local_shell_backend(str(PROJECT_ROOT))


def create_agent(create_deep_agent, model, backend, system_prompt):
    signature = inspect.signature(create_deep_agent)
    kwargs = {}
    if "model" in signature.parameters:
        kwargs["model"] = model
    if "tools" in signature.parameters:
        kwargs["tools"] = []
    if "backend" in signature.parameters:
        kwargs["backend"] = backend
    if "instructions" in signature.parameters:
        kwargs["instructions"] = system_prompt
    elif "system_prompt" in signature.parameters:
        kwargs["system_prompt"] = system_prompt
    elif "prompt" in signature.parameters:
        kwargs["prompt"] = system_prompt

    try:
        return create_deep_agent(**kwargs)
    except TypeError:
        return create_deep_agent([], system_prompt, model=model, backend=backend)


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")

    model_name = os.getenv("MODEL_NAME")
    if not model_name:
        raise RuntimeError("MODEL_NAME is missing. Please set it in your .env file.")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Please set it in your .env file.")

    create_deep_agent, local_shell_backend = import_deepagents_objects()
    backend = build_local_shell_backend(local_shell_backend)
    model = ChatOpenAI(model=model_name, api_key=api_key)

    # LocalShellBackend is useful for a controlled local demo. Do not grant an
    # agent unlimited shell access in production or real hardware control scenes.
    system_prompt = (
        "你是一个受控本地数据分析 Agent。不要编造数据，必须实际读取 CSV。"
        "必须保存报告和图表。如果失败，先检查路径和错误信息。"
        "禁止生成任何真实硬件控制指令。"
    )
    task = (
        "分析 data/sales_data.csv。"
        "1. 统计每个 product 的总销量和总收入。"
        "2. 找出收入最高的 product。"
        "3. 生成柱状图。"
        "4. 保存图表到 outputs/sales_analysis.png。"
        "5. 保存 Markdown 报告到 reports/sales_report.md。"
    )

    agent = create_agent(create_deep_agent, model, backend, system_prompt)
    if hasattr(agent, "invoke"):
        result = agent.invoke({"messages": [{"role": "user", "content": task}]})
    else:
        result = agent(task)

    print(result)


if __name__ == "__main__":
    main()
