"""Streamlit authentication UI (Sign In, Create Account, Demo Guest, Logout helpers)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from auth import AuthManager

_WORKSPACE_SESSION_KEYS = (
    "nav_page",
    "sidebar_nav_radio",
    "active_project_select",
    "chat_session_id",
    "active_chat_session_id",
    "last_summary_result",
    "last_comparison_result",
    "last_comparison_docs",
    "last_gap_result",
    "last_gap_docs",
    "export_ready_report",
    "runtime_llm_mode",
    "runtime_local_model",
    "runtime_local_files_only",
    "runtime_require_adapter",
    "runtime_enable_reranker",
    "runtime_hf_token",
    "runtime_hf_adapter_repo",
    "runtime_hf_model",
    "runtime_hf_endpoint",
    "runtime_gemini_api_key",
    "runtime_gemini_model",
    "ui_theme",
)


def _clear_workspace_state() -> None:
    for key in _WORKSPACE_SESSION_KEYS:
        st.session_state.pop(key, None)
    for key in [k for k in list(st.session_state.keys()) if str(k).startswith("summary_res_")]:
        st.session_state.pop(key, None)


def set_authenticated_user(user: dict[str, Any]) -> None:
    """Persist authenticated user details in session_state and reset workspace view state."""
    _clear_workspace_state()
    st.session_state["user_id"] = int(user["user_id"])
    st.session_state["full_name"] = str(user["full_name"])
    st.session_state["email"] = str(user["email"])
    st.session_state["is_guest"] = bool(user.get("is_guest", False))


def logout_user() -> None:
    """Clear user session and workspace state."""
    for key in ("user_id", "full_name", "email", "is_guest"):
        st.session_state.pop(key, None)
    _clear_workspace_state()


def get_user_initials(full_name: str) -> str:
    parts = [p for p in (full_name or "U").strip().split() if p]
    if len(parts) >= 2:
        return (parts[0][0] + parts[-1][0]).upper()
    return (parts[0][:2] if parts else "U").upper()


def render_auth_screen(auth_manager: AuthManager) -> None:
    """Render the login, account registration, and demo guest landing screen."""
    if "ui_theme" not in st.session_state:
        st.session_state["ui_theme"] = "dark"

    _, top_right = st.columns([4.5, 1.2])
    with top_right:
        is_dark = st.toggle(
            "Emerald Dark Theme",
            value=(st.session_state["ui_theme"] == "dark"),
            key="auth_theme_toggle",
        )
        new_theme = "dark" if is_dark else "light"
        if new_theme != st.session_state["ui_theme"]:
            st.session_state["ui_theme"] = new_theme
            st.rerun()

    _, center_col, _ = st.columns([1, 1.65, 1])
    with center_col:
        st.markdown(
            """
            <div class="ss-auth-hero">
                <p class="ss-hero-title" style="font-size:1.85rem;">ScholarSync AI</p>
                <p class="ss-hero-sub">
                    Autonomous Research Paper Assistant Using Retrieval-Augmented Generation
                </p>
                <span class="ss-auth-pill">Private Multi-User Workspaces &bull; Local Vector Retrieval</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        sign_in_tab, register_tab = st.tabs(["Sign In", "Create Account"])

        with sign_in_tab:
            with st.form("auth_login_form", clear_on_submit=False):
                login_email = st.text_input(
                    "Email Address",
                    placeholder="researcher@university.edu",
                    key="auth_login_email",
                )
                login_password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password",
                    key="auth_login_password",
                )
                submitted_login = st.form_submit_button(
                    "Sign In",
                    type="primary",
                    use_container_width=True,
                )
            if submitted_login:
                res = auth_manager.authenticate_user(login_email, login_password)
                if res.get("success"):
                    set_authenticated_user(res["user"])
                    st.rerun()
                else:
                    st.error(res.get("error", "Authentication failed."))

        with register_tab:
            with st.form("auth_register_form", clear_on_submit=False):
                reg_name = st.text_input(
                    "Full Name",
                    placeholder="Full Name",
                    key="auth_reg_name",
                )
                reg_email = st.text_input(
                    "Email Address",
                    placeholder="researcher@university.edu",
                    key="auth_reg_email",
                )
                reg_password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Minimum 6 characters",
                    key="auth_reg_password",
                )
                reg_confirm = st.text_input(
                    "Confirm Password",
                    type="password",
                    placeholder="Re-enter your password",
                    key="auth_reg_confirm",
                )
                submitted_register = st.form_submit_button(
                    "Create Private Workspace",
                    type="primary",
                    use_container_width=True,
                )
            if submitted_register:
                if reg_password != reg_confirm:
                    st.error("Passwords do not match.")
                else:
                    res = auth_manager.register_user(reg_name, reg_email, reg_password)
                    if res.get("success"):
                        set_authenticated_user(res["user"])
                        st.rerun()
                    else:
                        st.error(res.get("error", "Could not create account."))

        st.divider()
        st.caption(
            "Launch a temporary isolated Demo Guest workspace with its own private SQLite database and vector collection."
        )
        if st.button(
            "Continue as Demo Guest",
            key="auth_demo_guest_btn",
            use_container_width=True,
        ):
            guest_res = auth_manager.create_demo_guest()
            set_authenticated_user(guest_res["user"])
            st.rerun()

        st.caption("Isolated research workspaces with PBKDF2-SHA256 credential hashing.")
