from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted(p.name for p in (ROOT / "dashboard" / "views").glob("*.py"))


@pytest.mark.parametrize("page", PAGES)
def test_page_opens_without_errors(page, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "dashboard"))
    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    app.switch_page(f"views/{page}").run()
    assert not app.exception
    assert app.title


@pytest.mark.parametrize("page", PAGES)
def test_page_opens_at_early_and_last_weeks(page, monkeypatch):
    """The first weeks have no earlier weeks to compare with (drift starts at week 14)."""
    monkeypatch.syspath_prepend(str(ROOT / "dashboard"))
    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    weeks = [int(option.split()[-1]) for option in app.select_slider[0].options]
    app.switch_page(f"views/{page}")
    for week in [*weeks[:8], weeks[-1]]:
        app.session_state["week"] = week
        app.run()
        assert not app.exception, f"week {week}"
        assert app.title


def test_app_file_controls_every_page():
    """A folder named "pages" would let Streamlit open pages without app.py (see app.py)."""
    assert not (ROOT / "dashboard" / "pages").exists()
