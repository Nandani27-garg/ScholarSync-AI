"""Streamlit UI smoke tests verifying all 10 navigation pages render without exceptions."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from components.sidebar import PAGES


def test_all_pages_render_without_exceptions():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at.exception

    for _, label in PAGES:
        at.radio(key="sidebar_nav_radio").set_value(label).run()
        assert not at.exception, f"Exception while rendering {label}: {at.exception}"
