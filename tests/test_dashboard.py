from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted(p.name for p in (ROOT / "dashboard" / "pages").glob("*.py"))


@pytest.mark.parametrize("page", PAGES)
def test_page_opens_without_errors(page, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "dashboard"))
    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    app.switch_page(f"pages/{page}").run()
    assert not app.exception
    assert app.title
