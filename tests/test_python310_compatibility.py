from __future__ import annotations

from datetime import datetime, timedelta, tzinfo

import autolab_agent.paper_rag as paper_rag


def test_paper_rag_import_exposes_utc_timezone() -> None:
    assert paper_rag.__name__ == "autolab_agent.paper_rag"
    assert isinstance(paper_rag.UTC, tzinfo)


def test_utc_compatibility_timezone_is_aware_and_zero_offset() -> None:
    current = datetime.now(paper_rag.UTC)

    assert current.tzinfo is not None
    assert current.utcoffset() == timedelta(0)
    assert current.isoformat()
    assert current.isoformat().endswith("+00:00")
