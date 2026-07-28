from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Run the manually requested live-LLM connectivity check."""

    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Please set it in your .env file.")

    model_name = os.getenv("MODEL_NAME")
    if not model_name:
        raise RuntimeError("MODEL_NAME is missing. Please set it in your .env file.")

    base_url = os.getenv("OPENAI_BASE_URL")
    llm = ChatOpenAI(model=model_name, api_key=api_key, base_url=base_url)
    response = llm.invoke(
        "Please return a JSON AI Agent learning plan with fields: "
        "goal, first_task, required_skills."
    )
    print(response.content)


if __name__ == "__main__":
    main()
