"""Streamlit UI smoke tests verifying auth gate, demo guest flow, logout, and all 10 pages."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from components.sidebar import PAGES


def test_auth_gate_demo_guest_all_pages_and_logout():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=25).run()
    assert not at.exception
    assert "user_id" not in at.session_state

    # Enter as an isolated Demo Guest
    at.button(key="auth_demo_guest_btn").click().run()
    assert not at.exception
    assert at.session_state["user_id"] >= 1
    assert at.session_state["is_guest"] is True

    # Verify all 10 authenticated pages render without exceptions
    for _, label in PAGES:
        at.radio(key="sidebar_nav_radio").set_value(label).run()
        assert not at.exception, f"Exception while rendering {label}: {at.exception}"

    # Verify logout clears session cleanly and returns to auth screen
    at.button(key="sidebar_logout_btn").click().run()
    assert not at.exception
    assert "user_id" not in at.session_state
