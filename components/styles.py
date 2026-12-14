"""Custom CSS themes (Emerald & Slate Academic Dark + Light Academic) for ScholarSync AI."""

from __future__ import annotations

import streamlit as st


def inject_custom_css(theme: str = "dark") -> None:
    is_dark = theme == "dark"

    bg_main = "#0F172A" if is_dark else "#F8FAFC"
    bg_sidebar = "#1E293B" if is_dark else "#FFFFFF"
    bg_card = "#1E293B" if is_dark else "#FFFFFF"
    bg_card_alt = "#273549" if is_dark else "#ECFDF5"
    border_col = "#334155" if is_dark else "#CBD5E1"
    text_primary = "#F8FAFC" if is_dark else "#0F172A"
    text_muted = "#94A3B8" if is_dark else "#475569"

    accent_primary = "#10B981"
    accent_hover = "#059669"
    accent_soft = "#34D399" if is_dark else "#047857"
    accent_info = "#38BDF8" if is_dark else "#0369A1"

    hero_bg = (
        "linear-gradient(135deg, rgba(16, 185, 129, 0.16) 0%, rgba(30, 41, 59, 0.96) 55%, rgba(15, 23, 42, 0.98) 100%)"
        if is_dark
        else "linear-gradient(135deg, rgba(16, 185, 129, 0.14) 0%, rgba(236, 253, 245, 0.95) 60%, rgba(248, 250, 252, 1) 100%)"
    )
    hero_title_grad = (
        "linear-gradient(90deg, #34D399, #10B981, #38BDF8)"
        if is_dark
        else "linear-gradient(90deg, #047857, #059669, #0369A1)"
    )

    sup_fg = "#34D399" if is_dark else "#065F46"
    sup_bg = "rgba(16, 185, 129, 0.18)" if is_dark else "#D1FAE5"
    part_fg = "#FBBF24" if is_dark else "#92400E"
    part_bg = "rgba(245, 158, 11, 0.18)" if is_dark else "#FEF3C7"
    insuff_fg = "#CBD5E1" if is_dark else "#334155"
    insuff_bg = "rgba(148, 163, 184, 0.20)" if is_dark else "#E2E8F0"
    conf_fg = "#FCA5A5" if is_dark else "#991B1B"
    conf_bg = "rgba(239, 68, 68, 0.20)" if is_dark else "#FEE2E2"

    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    .stApp {{
        background: {bg_main};
        color: {text_primary};
    }}

    /* Ensure headings, markdown, and captions stay high-contrast in both modes */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label {{
        color: {text_primary};
    }}

    .stApp [data-testid="stCaptionContainer"], .stApp .stCaption {{
        color: {text_muted};
    }}

    hr {{
        border-color: {border_col};
    }}

    section[data-testid="stSidebar"] {{
        background: {bg_sidebar};
        border-right: 1px solid {border_col};
    }}

    section[data-testid="stSidebar"] * {{
        color: {text_primary};
    }}

    /* Subtle entrance animation */
    @keyframes fadeSlideIn {{
        from {{ opacity: 0; transform: translateY(6px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}

    .ss-hero {{
        background: {hero_bg};
        border: 1px solid {border_col};
        border-radius: 16px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.5rem;
        animation: fadeSlideIn 0.35s ease-out;
    }}

    .ss-hero-title {{
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0 0 0.4rem 0;
        background: {hero_title_grad};
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }}

    .ss-hero-sub {{
        color: {text_muted};
        font-size: 1rem;
        line-height: 1.55;
        margin: 0;
    }}

    .ss-card {{
        background: {bg_card};
        border: 1px solid {border_col};
        border-radius: 14px;
        padding: 1.05rem 1.1rem;
        margin-bottom: 1rem;
        transition: transform 0.18s ease, border-color 0.18s ease;
        animation: fadeSlideIn 0.3s ease-out;
        word-break: break-word;
        overflow-wrap: break-word;
    }}

    .ss-doc-filename {{
        display: inline-block;
        max-width: 100%;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        vertical-align: bottom;
        font-weight: 700;
        color: {text_primary};
    }}

    .ss-doc-paper-title {{
        display: block;
        margin-top: 0.15rem;
        margin-bottom: 0.25rem;
        font-size: 0.88rem;
        color: {text_muted};
        word-break: break-word;
        overflow-wrap: break-word;
    }}

    .ss-card:hover {{
        border-color: {accent_primary};
    }}

    .ss-metric-label {{
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {text_muted};
        font-weight: 600;
        margin-bottom: 0.35rem;
        word-break: normal;
        overflow-wrap: normal;
    }}

    .ss-metric-val {{
        font-size: 1.85rem;
        font-weight: 700;
        color: {text_primary};
        line-height: 1.15;
    }}

    .ss-metric-sub {{
        font-size: 0.8rem;
        color: {accent_soft};
        margin-top: 0.3rem;
    }}

    .ss-badge {{
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }}

    .ss-badge-supported {{
        background: {sup_bg};
        color: {sup_fg};
        border: 1px solid rgba(16, 185, 129, 0.45);
    }}

    .ss-badge-partial {{
        background: {part_bg};
        color: {part_fg};
        border: 1px solid rgba(245, 158, 11, 0.45);
    }}

    .ss-badge-insufficient {{
        background: {insuff_bg};
        color: {insuff_fg};
        border: 1px solid rgba(148, 163, 184, 0.45);
    }}

    .ss-badge-conflict {{
        background: {conf_bg};
        color: {conf_fg};
        border: 1px solid rgba(239, 68, 68, 0.45);
    }}

    .ss-citation-box {{
        background: {bg_card_alt};
        border-left: 3px solid {accent_primary};
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.6rem;
        font-size: 0.9rem;
        color: {text_primary};
    }}

    .ss-brand-box {{
        padding: 0.5rem 0.2rem 1rem 0.2rem;
        border-bottom: 1px solid {border_col};
        margin-bottom: 0.85rem;
    }}

    .ss-brand-title {{
        font-size: 1.25rem;
        font-weight: 700;
        color: {text_primary};
        margin: 0;
    }}

    .ss-brand-tag {{
        font-size: 0.75rem;
        color: {accent_soft};
        margin: 0.15rem 0 0 0;
    }}

    /* High-contrast buttons with Emerald Green primary accent */
    .stButton > button, .stDownloadButton > button {{
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.15s ease;
        border: 1px solid {border_col};
        background: {bg_card};
        color: {text_primary};
    }}

    .stButton > button:hover, .stDownloadButton > button:hover {{
        border-color: {accent_primary};
        color: {accent_soft};
    }}

    .stButton > button[kind="primary"] {{
        background: {accent_primary};
        border: 1px solid {accent_primary};
        color: #06281E;
        font-weight: 700;
    }}

    .stButton > button[kind="primary"]:hover {{
        background: {accent_hover};
        border-color: {accent_hover};
        color: #F8FAFC;
    }}

    /* Expanders, tabs, and inputs */
    div[data-testid="stExpander"] {{
        background: {bg_card};
        border: 1px solid {border_col};
        border-radius: 12px;
    }}

    div[data-testid="stExpander"] summary {{
        color: {text_primary};
    }}

    button[data-baseweb="tab"][aria-selected="true"] {{
        color: {accent_soft};
        border-bottom-color: {accent_primary};
    }}

    div[data-testid="stAlert"] {{
        border-radius: 10px;
        border: 1px solid {border_col};
    }}

    /* Inline code readability */
    code {{
        color: {accent_info};
        background: {bg_card_alt};
        padding: 0.1rem 0.35rem;
        border-radius: 5px;
    }}

    .ss-comparison-table {{
        table-layout: fixed;
        width: 100%;
        border-collapse: collapse;
        word-wrap: break-word;
        overflow-wrap: break-word;
        background: {bg_card};
        border: 1px solid {border_col};
        border-radius: 12px;
        margin-bottom: 1rem;
        font-size: 0.9rem;
    }}

    .ss-comparison-table th {{
        background: {bg_card_alt};
        color: {text_primary};
        font-weight: 600;
        text-align: left;
        padding: 0.75rem 0.85rem;
        border: 1px solid {border_col};
        vertical-align: top;
        white-space: normal;
        word-wrap: break-word;
        overflow-wrap: anywhere;
    }}

    .ss-comparison-table td {{
        color: {text_primary};
        padding: 0.7rem 0.85rem;
        border: 1px solid {border_col};
        vertical-align: top;
        line-height: 1.5;
        white-space: normal;
        word-wrap: break-word;
        overflow-wrap: anywhere;
    }}

    .ss-comparison-table td.ss-dim-col {{
        font-weight: 600;
        background: {bg_card_alt};
    }}

    /* Auth screen & sidebar user profile badge */
    .ss-auth-hero {{
        background: {hero_bg};
        border: 1px solid {border_col};
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.15rem;
        text-align: center;
        animation: fadeSlideIn 0.35s ease-out;
    }}

    .ss-auth-pill {{
        display: inline-block;
        margin-top: 0.65rem;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background: {sup_bg};
        color: {sup_fg};
        border: 1px solid rgba(16, 185, 129, 0.45);
    }}

    .ss-user-badge {{
        display: flex;
        align-items: center;
        gap: 0.65rem;
        background: {bg_card_alt};
        border: 1px solid {border_col};
        border-radius: 12px;
        padding: 0.65rem 0.75rem;
        margin-bottom: 0.6rem;
    }}

    .ss-user-avatar {{
        width: 34px;
        height: 34px;
        min-width: 34px;
        border-radius: 999px;
        background: {accent_primary};
        color: #06281E !important;
        font-weight: 700;
        font-size: 0.85rem;
        display: flex;
        align-items: center;
        justify-content: center;
        letter-spacing: 0.02em;
    }}

    .ss-user-meta {{
        min-width: 0;
        flex: 1;
    }}

    .ss-user-name {{
        font-size: 0.88rem;
        font-weight: 700;
        color: {text_primary};
        margin: 0;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}

    .ss-user-email {{
        font-size: 0.73rem;
        color: {text_muted};
        margin: 0.08rem 0 0 0;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
