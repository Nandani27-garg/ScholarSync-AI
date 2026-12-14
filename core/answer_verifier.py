"""Evidence-based answer verification layer for ScholarSync AI."""

from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any

from core.citation_manager import CitationManager
from database.models import RetrievedChunk, VerificationReport
from services.export_service import latex_to_plain_unicode

_INLINE_LATEX_RE = re.compile(
    r"(\$\$(.+?)\$\$"
    r"|\\\[(.+?)\\\]"
    r"|\\\((.+?)\\\)"
    r"|(?<!\\)\$((?:[^$\n]|\\\$)+?)(?<!\\)\$)",
    flags=re.DOTALL,
)


def normalize_math_text(text: str) -> str:
    """Convert inline/display LaTeX expressions into clean plain-text tokens for claim verification."""
    def _sub(m: re.Match[str]) -> str:
        expr = m.group(2) or m.group(3) or m.group(4) or m.group(5) or ""
        return " " + latex_to_plain_unicode(expr) + " "

    out = _INLINE_LATEX_RE.sub(_sub, text or "")
    # Replace math subscript/superscript markers while preserving filenames like my_paper_11.pdf
    out = re.sub(
        r"\b[A-Za-z0-9_\-\.]+\.(?:pdf|docx|csv|txt)\b|([_^])",
        lambda m: " " if m.group(1) else m.group(0),
        out,
        flags=re.I,
    )
    return re.sub(r"\s{2,}", " ", out).strip()

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "could", "would", "should",
    "into", "than", "then", "also", "such", "their", "there", "these", "those",
    "which", "when", "where", "while", "using", "used", "based", "paper", "study",
    "model", "models", "results", "show", "shows", "proposed", "method",
}

_GENERIC_CONFLICT_TERMS = _STOPWORDS | {
    "retrieval", "document", "documents", "system", "systems", "query", "queries",
    "text", "context", "information", "data", "approach", "research", "framework",
    "section", "table", "figure", "page", "evaluation", "metric", "metrics",
    "performance", "score", "scores", "vector", "dense", "sparse", "search",
}

_INTRO_BOILERPLATE_PREFIXES = (
    "based on the retrieved",
    "based on the provided",
    "based on the uploaded",
    "according to the retrieved",
    "according to the provided",
    "according to the uploaded",
    "from the retrieved",
    "from the provided",
    "from the uploaded",
    "in the provided",
    "in the retrieved",
    "the retrieved context",
    "the retrieved passages",
    "the provided documents",
    "the uploaded documents",
)

_META_SENTENCE_PATTERNS = (
    r"^(?:here (?:is|are)|below (?:is|are)|the following)\b",
    r"^(?:in summary|to summarize|overall|in conclusion|together, these)\b",
    r"^(?:these (?:papers|documents|studies|sources) (?:cover|discuss|explore|highlight|present))\b",
    r"^(?:this (?:answer|summary|overview) (?:synthesizes|covers|highlights|outlines))\b",
)


def _content_tokens(text: str) -> set[str]:
    norm = normalize_math_text(text)
    tokens = set(re.findall(r"[a-z0-9]{3,}", norm.lower()))
    return tokens - _STOPWORDS


def _extract_numbers(text: str) -> set[str]:
    # Ignore document filenames (e.g. "11.pdf", "ch14.pdf") and page/section/figure labels
    cleaned = re.sub(r"\b[A-Za-z0-9_\-\.]+\.(?:pdf|docx|csv|txt)\b", " ", text or "", flags=re.I)
    cleaned = re.sub(
        r"\b(?:p\.|pp\.|page|section|sec\.|chapter|ch\.|fig\.|figure|table)\s*\d+(?:\.\d+)*\b",
        " ",
        cleaned,
        flags=re.I,
    )
    return set(re.findall(r"\b\d+(?:\.\d+)?%?", cleaned))


def _strip_intro_prefix(sentence: str) -> str:
    """If a sentence begins with 'Based on the retrieved context, <actual claim>', return <actual claim>."""
    lower = sentence.lower()
    for prefix in _INTRO_BOILERPLATE_PREFIXES:
        if lower.startswith(prefix):
            comma_idx = sentence.find(",")
            if comma_idx != -1 and comma_idx < 75:
                remainder = sentence[comma_idx + 1 :].strip()
                # If remainder is just "here is a summary..." treat as meta boilerplate
                if any(re.match(p, remainder.lower()) for p in _META_SENTENCE_PATTERNS):
                    return ""
                return remainder
            return ""
    return sentence


def _is_meta_or_transition_sentence(sentence: str) -> bool:
    s = re.sub(r"[*_`#]", "", (sentence or "")).strip()
    if len(s) < 20:
        return True
    lower = s.lower()
    if any(re.match(pat, lower) for pat in _META_SENTENCE_PATTERNS):
        return True
    # Pure transitional sentences without concrete technical content or numbers
    if lower.startswith(("additionally,", "furthermore,", "moreover,", "however,", "in contrast,")) and len(s) < 55:
        return True
    return False


def _split_claims(answer_text: str) -> list[str]:
    if not answer_text:
        return []
    # Remove bracketed citation markers and normalize LaTeX math into plain readable clauses
    cleaned = re.sub(r"\[[^\]]+\]", "", answer_text)
    cleaned = "\n".join(normalize_math_text(ln) for ln in cleaned.splitlines())
    claims: list[str] = []

    for raw_ln in cleaned.splitlines():
        raw_stripped = raw_ln.strip()
        if not raw_stripped:
            continue
        # Skip Markdown headings (#, ##, ###, ...) and horizontal rules
        if re.match(r"^#{1,6}\s+", raw_stripped) or re.match(r"^[-*_]{3,}$", raw_stripped):
            continue
        # Skip standalone bold headings (e.g. "**Key Takeaways:**" or "**1. Sparse Retrieval**")
        if re.match(r"^\*\*[^*\n]{2,80}\*\*:?$", raw_stripped):
            continue
        # Skip numbered section subheaders without sentence punctuation (e.g. "1. Sparse Retrieval")
        if re.match(r"^\d+\.\s+[A-Z][^.!?\n]{2,60}$", raw_stripped):
            continue

        line = raw_stripped.strip(" \t-*•")
        if not line or (line.endswith(":") and len(line) < 75):
            continue

        sentences = re.split(r"(?<=[.!?])\s+", line)
        for s in sentences:
            s_clean = re.sub(r"^\*\*|\*\*$", "", s.strip()).strip()
            if not s_clean:
                continue
            s_clean = _strip_intro_prefix(s_clean)
            if not s_clean or _is_meta_or_transition_sentence(s_clean):
                continue
            claims.append(s_clean)
    return claims


def _is_insufficient_statement(text: str) -> bool:
    lower = (text or "").lower()
    markers = [
        "cannot be established from the uploaded documents",
        "does not contain enough evidence",
        "insufficient evidence",
        "not enough information",
        "not mentioned in the provided",
        "no relevant passages",
    ]
    return any(m in lower for m in markers)


class AnswerVerifier:
    """Verifies AI-generated answer claims against retrieved document passages."""

    def __init__(self, citation_manager: CitationManager | None = None) -> None:
        self.citation_manager = citation_manager or CitationManager()

    @staticmethod
    def _extract_entities(text: str) -> set[str]:
        """Extract proper-noun / acronym / benchmark entities (e.g., PubMedQA, MediRAG, MS MARCO)."""
        return {
            w.lower()
            for w in re.findall(r"\b(?:[A-Z][A-Za-z0-9\-]{2,}|[A-Z]{2,}[0-9]*)\b", text or "")
            if w.lower() not in _GENERIC_CONFLICT_TERMS
        }

    @staticmethod
    def _detect_conflicts(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
        """
        Conservative cross-document conflict detector:
        Flags conflicts only when two different documents report differing quantitative values
        on the same metric/benchmark (comparable units) or directly oppose each other on the
        same sentence-level claim.
        """
        conflicts: list[dict[str, Any]] = []
        if len(chunks) < 2:
            return conflicts

        metric_words = {"accuracy", "f1", "precision", "recall", "auc", "bleu", "rouge", "mrr", "ndcg", "error", "loss"}
        neg_re = re.compile(r"\b(?:not|never|fails to|unable to|does not|do not|cannot|did not)\b", re.I)

        for i in range(len(chunks)):
            for j in range(i + 1, len(chunks)):
                c1, c2 = chunks[i], chunks[j]
                if c1.document_id == c2.document_id:
                    continue

                t1 = set(re.findall(r"[a-z0-9]{3,}", c1.text.lower())) - _GENERIC_CONFLICT_TERMS
                t2 = set(re.findall(r"[a-z0-9]{3,}", c2.text.lower())) - _GENERIC_CONFLICT_TERMS
                shared_specific = t1 & t2
                shared_entities = AnswerVerifier._extract_entities(c1.text) & AnswerVerifier._extract_entities(c2.text)

                # 1. Quantitative metric difference on a shared benchmark/entity & comparable unit
                shared_metrics = (_content_tokens(c1.text) & _content_tokens(c2.text)) & metric_words
                if shared_metrics and (shared_entities or len(shared_specific) >= 4):
                    nums1 = {n for n in _extract_numbers(c1.text) if "%" in n or "." in n}
                    nums2 = {n for n in _extract_numbers(c2.text) if "%" in n or "." in n}
                    pct1 = {n for n in nums1 if "%" in n}
                    pct2 = {n for n in nums2 if "%" in n}
                    dec1 = {n for n in nums1 if "%" not in n}
                    dec2 = {n for n in nums2 if "%" not in n}
                    comparable_pct_conflict = bool(pct1 and pct2 and pct1 != pct2)
                    comparable_dec_conflict = bool(dec1 and dec2 and dec1 != dec2 and shared_entities)
                    if comparable_pct_conflict or comparable_dec_conflict:
                        conflicts.append(
                            {
                                "type": "Metric / Quantitative Difference",
                                "topic_terms": sorted(shared_metrics | shared_entities)[:5],
                                "source_a": f"{c1.document_name} (p. {c1.page_number})",
                                "excerpt_a": c1.text[:240],
                                "source_b": f"{c2.document_name} (p. {c2.page_number})",
                                "excerpt_b": c2.text[:240],
                            }
                        )
                        continue

                # 2. Sentence-level opposing polarity on the same specific subject/claim
                sents1 = [s.strip() for s in re.split(r"(?<=[.!?])\s+", c1.text) if len(s.strip()) >= 25]
                sents2 = [s.strip() for s in re.split(r"(?<=[.!?])\s+", c2.text) if len(s.strip()) >= 25]
                found_polarity_conflict = False
                for s1 in sents1:
                    st1 = set(re.findall(r"[a-z0-9]{3,}", s1.lower())) - _GENERIC_CONFLICT_TERMS
                    if len(st1) < 4:
                        continue
                    for s2 in sents2:
                        st2 = set(re.findall(r"[a-z0-9]{3,}", s2.lower())) - _GENERIC_CONFLICT_TERMS
                        overlap_sent = st1 & st2
                        union_sent = st1 | st2
                        jaccard = len(overlap_sent) / len(union_sent) if union_sent else 0.0
                        if len(overlap_sent) >= 5 and jaccard >= 0.45:
                            if bool(neg_re.search(s1)) != bool(neg_re.search(s2)):
                                conflicts.append(
                                    {
                                        "type": "Potential Polarity / Conclusion Difference",
                                        "topic_terms": sorted(overlap_sent)[:5],
                                        "source_a": f"{c1.document_name} (p. {c1.page_number})",
                                        "excerpt_a": s1[:240],
                                        "source_b": f"{c2.document_name} (p. {c2.page_number})",
                                        "excerpt_b": s2[:240],
                                    }
                                )
                                found_polarity_conflict = True
                                break
                    if found_polarity_conflict:
                        break
        return conflicts[:5]

    def verify(self, answer_text: str, retrieved_chunks: list[RetrievedChunk]) -> VerificationReport:
        if not retrieved_chunks:
            return VerificationReport(
                overall_status="Insufficient Evidence",
                summary="No source passages were retrieved to support this response.",
            )

        if _is_insufficient_statement(answer_text):
            return VerificationReport(
                overall_status="Insufficient Evidence",
                summary="The assistant explicitly reported that the uploaded documents lack sufficient evidence.",
            )

        claims = _split_claims(answer_text)
        if not claims:
            return VerificationReport(
                overall_status="Insufficient Evidence",
                summary="No verifiable factual claims could be parsed from the response.",
            )

        supported_claims: list[dict[str, Any]] = []
        unsupported_claims: list[dict[str, Any]] = []

        for claim in claims:
            claim_tokens = _content_tokens(claim)
            claim_nums = _extract_numbers(claim)
            best_score = 0.0
            best_chunk: RetrievedChunk | None = None
            missing_nums: set[str] = set()

            for chunk in retrieved_chunks:
                chunk_tokens = _content_tokens(chunk.text)
                if not claim_tokens:
                    continue
                overlap = len(claim_tokens & chunk_tokens) / len(claim_tokens)
                chunk_nums = _extract_numbers(chunk.text)
                unmatched_nums = {n for n in claim_nums if n not in chunk_nums and len(n) >= 2}
                effective_score = overlap - (0.25 * len(unmatched_nums))
                if effective_score > best_score:
                    best_score = effective_score
                    best_chunk = chunk
                    missing_nums = unmatched_nums

            if best_chunk is not None and best_score >= 0.35 and not missing_nums:
                supported_claims.append(
                    {
                        "claim": claim,
                        "support_score": round(best_score, 2),
                        "source": f"{best_chunk.document_name} (p. {best_chunk.page_number})",
                        "chunk_id": best_chunk.chunk_id,
                    }
                )
            else:
                reason = "Low lexical/evidence overlap with retrieved passages."
                if missing_nums:
                    reason = f"Numeric values {sorted(missing_nums)} not verified in best matching passage."
                unsupported_claims.append(
                    {
                        "claim": claim,
                        "support_score": round(max(0.0, best_score), 2),
                        "reason": reason,
                        "closest_source": (
                            f"{best_chunk.document_name} (p. {best_chunk.page_number})"
                            if best_chunk
                            else "None"
                        ),
                    }
                )

        citation_audit = self.citation_manager.audit_answer_citations(answer_text, retrieved_chunks)
        for bad_ref in citation_audit["unverified_citations"]:
            unsupported_claims.append(
                {
                    "claim": f"Citation reference [{bad_ref['document_name']}, p. {bad_ref['page_number']}]",
                    "support_score": 0.0,
                    "reason": "Cited document/page was not present in the retrieved context.",
                    "closest_source": "None",
                }
            )

        conflicts = self._detect_conflicts(retrieved_chunks)

        if conflicts:
            status = "Conflicting Evidence"
        elif supported_claims and not unsupported_claims:
            status = "Supported"
        elif supported_claims and unsupported_claims:
            status = "Partially Supported"
        else:
            status = "Insufficient Evidence"

        summary = (
            f"{len(supported_claims)} claim(s) aligned with retrieved passages, "
            f"{len(unsupported_claims)} claim(s) flagged for manual verification, "
            f"{len(conflicts)} potential cross-document difference(s) detected. "
            "Automated verification is heuristic and does not guarantee factual perfection."
        )

        return VerificationReport(
            overall_status=status,
            supported_claims=supported_claims,
            unsupported_claims=unsupported_claims,
            conflicting_evidence=conflicts,
            summary=summary,
        )

    @staticmethod
    def to_dict(report: VerificationReport) -> dict[str, Any]:
        return asdict(report)
