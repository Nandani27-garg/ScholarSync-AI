"""Reusable SaaS card and badge UI components."""

from __future__ import annotations

import html
import streamlit as st


def render_hero_banner(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="ss-hero">
            <h1 class="ss-hero-title">{html.escape(title)}</h1>
            <p class="ss-hero-sub">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str | int, subtext: str = "") -> None:
    sub_html = f'<div class="ss-metric-sub">{html.escape(subtext)}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="ss-card">
            <div class="ss-metric-label">{html.escape(label)}</div>
            <div class="ss-metric-val">{html.escape(str(value))}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_feature_card(tag: str, title: str, description: str) -> None:
    tag_clean = (tag or "").strip()
    tag_html = f'<div class="ss-metric-label" style="margin-bottom:0.25rem;">{html.escape(tag_clean)}</div>' if tag_clean else ""
    st.markdown(
        f"""
        <div class="ss-card">
            {tag_html}
            <div style="font-size:1.05rem; margin-bottom:0.3rem;"><strong>{html.escape(title)}</strong></div>
            <div style="font-size:0.88rem; opacity:0.86; line-height:1.45;">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(status: str) -> str:
    s = (status or "").strip()
    lower = s.lower()
    if lower in {"supported", "indexed"}:
        cls = "ss-badge-supported"
    elif "partial" in lower or lower == "processing":
        cls = "ss-badge-partial"
    elif "conflict" in lower or lower == "failed":
        cls = "ss-badge-conflict"
    else:
        cls = "ss-badge-insufficient"
    return f'<span class="ss-badge {cls}">{html.escape(s or "Unknown")}</span>'
