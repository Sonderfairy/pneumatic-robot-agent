from __future__ import annotations

from pathlib import Path
import sys

import fitz

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from autolab_agent.paper_rag import clean_extracted_text
from autolab_agent.io_utils import write_markdown


def choose_pdf_path(default_path: Path) -> Path:
    if default_path.exists():
        return default_path
    candidates = sorted(default_path.parent.glob("*.pdf"))
    if len(candidates) == 1:
        print(f"Default PDF not found: {default_path}")
        print(f"Using the only PDF found instead: {candidates[0]}")
        return candidates[0]
    return default_path


def build_report(pdf_path: Path, page_infos: list[dict]) -> str:
    short_pages = [info for info in page_infos if info["text_length"] < 50]
    lines = [
        "# PDF Text Quality Report",
        "",
        "## Summary",
        "",
        f"- PDF file: `{pdf_path.as_posix()}`",
        f"- Total inspected pages: {len(page_infos)}",
        f"- Pages with very short extracted text: {len(short_pages)}",
        "",
        "## Page Preview",
        "",
    ]
    for info in page_infos:
        lines.extend(
            [
                f"### Page {info['page']}",
                "",
                f"- text length: {info['text_length']}",
                f"- possible scanned page: {'yes' if info['text_length'] < 50 else 'no'}",
                "",
                "```text",
                info["preview"],
                "```",
                "",
            ]
        )
    lines.extend(
        [
            "## Notes",
            "",
            "- 复杂公式、上下标、矩阵符号可能在 PDF 文本提取中乱码。",
            "- 如果整页没有可选中文本，可能需要 OCR 或寻找 Word/文本版。",
            "- 本项目第一版 RAG 优先用于正文、实验平台、控制算法描述、评价指标等文字内容。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    pdf_path = choose_pdf_path(Path("data/papers/senior_thesis.pdf"))
    report_path = Path("reports/pdf_text_quality_report.md")

    if not pdf_path.exists():
        print(f"PDF file not found: {pdf_path}")
        print("Please put your thesis PDF at data/papers/senior_thesis.pdf")
        return

    page_infos: list[dict] = []
    with fitz.open(pdf_path) as document:
        page_count = min(5, len(document))
        for page_index in range(page_count):
            page_number = page_index + 1
            text = clean_extracted_text(document[page_index].get_text("text", sort=True))
            preview = text[:500]
            page_infos.append(
                {
                    "page": page_number,
                    "text_length": len(text),
                    "preview": preview,
                }
            )
            print(f"Page {page_number}")
            print(f"- extracted text length: {len(text)}")
            if len(text) < 50:
                print("- possible scanned page")
            print("- preview:")
            print(preview)
            print()

    write_markdown(report_path, build_report(pdf_path, page_infos))
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
