"""Citation and evidence verification UI components."""

from __future__ import annotations

import html
import re
from typing import Any, Optional

import streamlit as st

from components.cards import status_badge_html
from services.export_service import latex_to_plain_unicode

_INLINE_LATEX_RE = re.compile(
    r"(\$\$(.+?)\$\$"
    r"|\\\[(.+?)\\\]"
    r"|\\\((.+?)\\\)"
    r"|(?<!\\)\$((?:[^$\n]|\\\$)+?)(?<!\\)\$)",
    flags=re.DOTALL,
)


def clean_verification_claim_text(text: str) -> str:
    """
    Convert any inline/display LaTeX in verification claims/excerpts into clean plain-text
    Unicode so Streamlit's KaTeX dual-DOM (MathML + HTML) never produces duplicated
    screen-reader tokens like 'MaxSim MaxSim' or 'Precision k Precision'.
    """
    src = text or ""

    def _sub_math(m: re.Match[str]) -> str:
        expr = m.group(2) or m.group(3) or m.group(4) or m.group(5) or ""
        return latex_to_plain_unicode(expr)

    cleaned = _INLINE_LATEX_RE.sub(_sub_math, src)
    # Escape any remaining literal '$' so Streamlit Markdown does not trigger KaTeX
    cleaned = cleaned.replace("$", r"\$")
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def render_verification_banner(verification: dict[str, Any], key_prefix: str = "") -> None:
    if not verification:
        return
    status = verification.get("overall_status", "Insufficient Evidence")
    summary = verification.get("summary", "")
    st.markdown(
        f"Verification Status: {status_badge_html(status)}",
        unsafe_allow_html=True,
    )
    if summary:
        st.caption(summary)

    supported = verification.get("supported_claims") or []
    unsupported = verification.get("unsupported_claims") or []
    conflicts = verification.get("conflicting_evidence") or []

    if supported or unsupported or conflicts:
        with st.expander("Inspect Evidence Verification Details", expanded=bool(conflicts)):
            if conflicts:
                st.warning(f"Detected {len(conflicts)} potential cross-document difference(s):")
                for c in conflicts:
                    ex_a = clean_verification_claim_text(str(c.get("excerpt_a", "")))
                    ex_b = clean_verification_claim_text(str(c.get("excerpt_b", "")))
                    st.markdown(
                        f"- **{c.get('type', 'Conflict')}** (terms: {', '.join(c.get('topic_terms', []))})\n"
                        f"  - `{c.get('source_a', '')}`: {ex_a}...\n"
                        f"  - `{c.get('source_b', '')}`: {ex_b}..."
                    )
            if unsupported:
                st.markdown("**Claims Flagged for Manual Verification:**")
                for u in unsupported:
                    claim_txt = clean_verification_claim_text(str(u.get("claim", "")))
                    reason_txt = clean_verification_claim_text(str(u.get("reason", "")))
                    st.markdown(
                        f"- {claim_txt}  \n"
                        f"  *Reason:* {reason_txt} (Closest source: `{u.get('closest_source', 'None')}`)"
                    )
            if supported:
                st.markdown("**Claims Aligned with Retrieved Passages:**")
                for s in supported:
                    claim_txt = clean_verification_claim_text(str(s.get("claim", "")))
                    st.markdown(
                        f"- {claim_txt} — `{s.get('source', '')}` (overlap={s.get('support_score', 0):.2f})"
                    )


def render_citations_panel(
    citations: list[dict[str, Any]],
    db: Any = None,
    project_id: Optional[int] = None,
    key_prefix: str = "msg",
) -> None:
    if not citations:
        return
    with st.expander(f"Source Citations & Retrieved Passages ({len(citations)})", expanded=False):
        for idx, c in enumerate(citations, start=1):
            doc_name = c.get("document_name", "Unknown")
            page_num = c.get("page_number", 0)
            sim = float(c.get("similarity", 0.0))
            verified = bool(c.get("verified_on_page", False))
            note = c.get("verification_note", "")
            passage = c.get("passage", "")

            ver_label = "Page-Verified" if verified else "Chunk-Indexed"
            st.markdown(
                f"""
                <div class="ss-citation-box">
                    <strong>[{idx}] {html.escape(str(doc_name))}</strong> &bull; Page <strong>{page_num}</strong>
                    &bull; Similarity: <code>{sim:.3f}</code> &bull; <em>{html.escape(ver_label)}</em><br/>
                    <span style="font-size:0.8rem; opacity:0.8;">{html.escape(note)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.text_area(
                label=f"Passage {idx} ({doc_name}, p. {page_num})",
                value=passage,
                height=110,
                disabled=True,
                key=f"{key_prefix}_cite_txt_{idx}",
                label_visibility="collapsed",
            )
            if db is not None:
                if st.button(
                    f"Save Passage #{idx}",
                    key=f"{key_prefix}_save_p_{idx}",
                ):
                    db.add_saved_passage(
                        document_id=c.get("document_id"),
                        document_name=doc_name,
                        page_number=int(page_num),
                        passage_text=passage,
                        note="Saved from AI Research Chat citation",
                        project_id=project_id,
                    )
                    st.toast(f"Saved passage from {doc_name} (p. {page_num})")
