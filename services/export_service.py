"""Export service rendering Markdown headings, lists, tables, citations, and LaTeX equations natively in PDF, DOCX, and CSV."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from docx import Document as DocxDocument
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import RGBColor
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from services.report_service import StructuredReport

_FONT_CACHE: Optional[tuple[str, str]] = None

_LATEX_SYMBOLS: dict[str, str] = {
    # Lowercase Greek
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ",
    "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν",
    "xi": "ξ", "pi": "π", "varpi": "ϖ", "rho": "ρ", "varrho": "ϱ",
    "sigma": "σ", "varsigma": "ς", "tau": "τ", "upsilon": "υ", "phi": "φ",
    "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    # Uppercase Greek
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ",
    "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    # Operators, relations, sets, calculus, arrows
    "sum": "∑", "prod": "∏", "int": "∫", "oint": "∮", "infty": "∞",
    "partial": "∂", "nabla": "∇", "sqrt": "√", "approx": "≈", "neq": "≠",
    "ne": "≠", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "pm": "±",
    "mp": "∓", "times": "×", "cdot": "·", "div": "÷", "star": "⋆",
    "in": "∈", "notin": "∉", "ni": "∋", "subset": "⊂", "subseteq": "⊆",
    "supset": "⊃", "supseteq": "⊇", "cup": "∪", "cap": "∩", "emptyset": "∅",
    "forall": "∀", "exists": "∃", "neg": "¬", "land": "∧", "lor": "∨",
    "rightarrow": "→", "to": "→", "leftarrow": "←", "leftrightarrow": "↔",
    "Rightarrow": "⇒", "Leftarrow": "⇐", "Leftrightarrow": "⇔", "iff": "⇔",
    "mapsto": "↦", "propto": "∝", "equiv": "≡", "sim": "∼", "simeq": "≃",
    "cong": "≅", "perp": "⊥", "parallel": "∥", "angle": "∠", "ell": "ℓ",
    "hbar": "ℏ", "degree": "°", "dots": "…", "ldots": "…", "cdots": "⋯",
    "vdots": "⋮", "ddots": "⋱",
    # Standard functions
    "log": "log", "ln": "ln", "exp": "exp", "sin": "sin", "cos": "cos",
    "tan": "tan", "cot": "cot", "sec": "sec", "csc": "csc", "max": "max",
    "min": "min", "sup": "sup", "inf": "inf", "argmax": "argmax",
    "argmin": "argmin", "lim": "lim", "Pr": "Pr", "det": "det", "dim": "dim",
    "arg": "arg", "deg": "deg",
}

_TEXT_WRAPPERS = (
    "text", "textrm", "textit", "textbf", "mathrm", "mathbf", "mathit",
    "mathcal", "mathbb", "mathsf", "mathtt", "operatorname", "boldsymbol",
)

# Inline tokenizer: display/inline LaTeX ($...$, $$...$$, \(...\), \[...\]), bold, italic, code, citation
_INLINE_TOKEN_RE = re.compile(
    r"(\$\$(.+?)\$\$"
    r"|\\\[(.+?)\\\]"
    r"|\\\((.+?)\\\)"
    r"|(?<!\\)\$((?:[^$\n]|\\\$)+?)(?<!\\)\$"
    r"|\*\*(.+?)\*\*"
    r"|__(.+?)__"
    r"|\*(?!\s)([^*\n]+?)(?<!\s)\*"
    r"|`([^`\n]+?)`"
    r"|(\[[^\]\n]+?(?:,\s*(?:p\.|pp\.|page)\s*\d+[^\]]*)\]))"
)


def _register_unicode_fonts() -> tuple[str, str]:
    """Register Unicode TrueType fonts for ReportLab so Greek & math symbols render cleanly."""
    global _FONT_CACHE
    if _FONT_CACHE is not None:
        return _FONT_CACHE

    candidates = [
        (
            "ScholarSans",
            {
                "normal": Path(r"C:\Windows\Fonts\segoeui.ttf"),
                "bold": Path(r"C:\Windows\Fonts\segoeuib.ttf"),
                "italic": Path(r"C:\Windows\Fonts\segoeuii.ttf"),
                "boldItalic": Path(r"C:\Windows\Fonts\segoeuiz.ttf"),
            },
        ),
        (
            "ScholarSans",
            {
                "normal": Path(r"C:\Windows\Fonts\arial.ttf"),
                "bold": Path(r"C:\Windows\Fonts\arialbd.ttf"),
                "italic": Path(r"C:\Windows\Fonts\ariali.ttf"),
                "boldItalic": Path(r"C:\Windows\Fonts\arialbi.ttf"),
            },
        ),
        (
            "ScholarSans",
            {
                "normal": Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                "bold": Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
                "italic": Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
                "boldItalic": Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"),
            },
        ),
    ]

    sans_name = "Helvetica"
    for family_name, paths in candidates:
        if paths["normal"].exists():
            try:
                pdfmetrics.registerFont(TTFont(family_name, str(paths["normal"])))
                b_name = family_name
                i_name = family_name
                bi_name = family_name
                if paths["bold"].exists():
                    b_name = f"{family_name}-Bold"
                    pdfmetrics.registerFont(TTFont(b_name, str(paths["bold"])))
                if paths["italic"].exists():
                    i_name = f"{family_name}-Italic"
                    pdfmetrics.registerFont(TTFont(i_name, str(paths["italic"])))
                if paths["boldItalic"].exists():
                    bi_name = f"{family_name}-BoldItalic"
                    pdfmetrics.registerFont(TTFont(bi_name, str(paths["boldItalic"])))
                pdfmetrics.registerFontFamily(
                    family_name,
                    normal=family_name,
                    bold=b_name,
                    italic=i_name,
                    boldItalic=bi_name,
                )
                sans_name = family_name
                break
            except Exception:
                sans_name = "Helvetica"

    mono_name = "Courier"
    for mono_path in (
        Path(r"C:\Windows\Fonts\consola.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
    ):
        if mono_path.exists():
            try:
                pdfmetrics.registerFont(TTFont("ScholarMono", str(mono_path)))
                mono_name = "ScholarMono"
                break
            except Exception:
                pass

    _FONT_CACHE = (sans_name, mono_name)
    return _FONT_CACHE


def _escape_xml(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _strip_stray_markdown(text: str) -> str:
    """Clean stray Markdown tokens and any un-delimited LaTeX fragments so exports stay readable."""
    cleaned = (text or "").replace("**", "").replace(r"\$", "$").replace("$$", "")
    # Remove stray standalone asterisks surrounded by whitespace
    cleaned = re.sub(r"(?<!\S)\*(?!\S)", "", cleaned)
    # Remove stray LaTeX artifacts if an LLM emitted raw LaTeX outside $...$ delimiters
    if any(tok in cleaned for tok in (r"\begin{", r"\end{", r"\text{", r"\frac{", r"\log", r"\\")):
        cleaned = _preprocess_latex(cleaned)
        cleaned = re.sub(r"_\{([^}]*)\}", r"\1", cleaned)
        cleaned = cleaned.replace("{", "").replace("}", "")
    # Remove unmatched standalone '$' (not currency like $100 or $5.2)
    cleaned = re.sub(r"(?<!\d)\$(?!\d)", "", cleaned)
    return cleaned


def _looks_like_currency(inner: str) -> bool:
    s = (inner or "").strip()
    if not s:
        return True
    # Currency like "$100 and $200" or "$50"
    if re.match(r"^\d[\d,.]*(?:\s*(?:k|m|b|million|billion|usd|inr|eur))?(?:\s+[a-z]{2,}.*)?$", s, flags=re.I):
        return True
    return False


def _read_balanced_braces(src: str, start_idx: int) -> tuple[str, int]:
    """Read '{...}' starting at start_idx, returning (inner, next_idx)."""
    if start_idx >= len(src) or src[start_idx] != "{":
        return "", start_idx
    depth = 0
    buf: list[str] = []
    idx = start_idx
    while idx < len(src):
        ch = src[idx]
        if ch == "{":
            if depth > 0:
                buf.append(ch)
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(buf), idx + 1
            buf.append(ch)
        else:
            buf.append(ch)
        idx += 1
    return "".join(buf), len(src)


def _convert_environments(src: str) -> str:
    """Convert LaTeX environments like \\begin{cases}...\\end{cases} and aligned blocks into clean plain text."""
    cases_pat = re.compile(r"\\begin\{cases\}(.*?)\\end\{cases\}", flags=re.DOTALL)

    def _cases_sub(m: re.Match[str]) -> str:
        body = m.group(1)
        raw_rows = [r.strip() for r in re.split(r"\\\\", body) if r.strip()]
        formatted: list[str] = []
        for row in raw_rows:
            cols = [c.strip() for c in row.split("&") if c.strip()]
            if len(cols) >= 2:
                expr_part = cols[0]
                cond_part = " ".join(cols[1:])
                if cond_part.lower() in {"otherwise", "else", "for all other cases"}:
                    formatted.append(f"else {expr_part}")
                else:
                    formatted.append(f"{expr_part} {cond_part}")
            elif cols:
                formatted.append(cols[0])
        if len(formatted) == 2 and formatted[1].lower().startswith("else "):
            return " ".join(formatted)
        return "; ".join(formatted)

    out = cases_pat.sub(_cases_sub, src)

    # Other multi-line alignment environments
    env_pat = re.compile(
        r"\\begin\{(?:aligned|align\*?|split|equation\*?|gather\*?|array|bmatrix|pmatrix|matrix)\}(?:\{[^}]*\})?(.*?)\\end\{(?:aligned|align\*?|split|equation\*?|gather\*?|array|bmatrix|pmatrix|matrix)\}",
        flags=re.DOTALL,
    )

    def _env_sub(m: re.Match[str]) -> str:
        inner = re.sub(r"\\\\", "; ", m.group(1))
        inner = inner.replace("&", " ")
        return re.sub(r"\s+", " ", inner).strip()

    out = env_pat.sub(_env_sub, out)
    # Strip any remaining generic \begin{...}, \end{...}, \\, and & alignment markers
    out = re.sub(r"\\(?:begin|end)\{[^}]*\}", " ", out)
    out = out.replace("\\\\", "; ").replace("&", " ")
    return out


def _preprocess_latex(expr: str) -> str:
    r"""Convert structural LaTeX commands (\begin{cases}, \frac, \sqrt, \text, Greek/math commands) to clean text."""
    s = (expr or "").strip()
    s = s.replace(r"\{", "{").replace(r"\}", "}").replace(r"\%", "%").replace(r"\$", "$")
    s = re.sub(r"\\(?:left|right)\s*([()\[\]|.]?)", r"\1", s)
    s = re.sub(r"\\(?:quad|qquad|,|;|!|:)", " ", s)

    # Unwrap \text{...}, \mathrm{...}, etc. BEFORE environment conversion so conditions read cleanly
    wrapper_pat = re.compile(r"\\(?:" + "|".join(_TEXT_WRAPPERS) + r")\s*\{")
    for _ in range(8):
        m = wrapper_pat.search(s)
        if not m:
            break
        inner, end_idx = _read_balanced_braces(s, m.end() - 1)
        # Preserve trailing/leading space inside \text{if }
        s = s[: m.start()] + inner + s[end_idx:]

    s = _convert_environments(s)

    # Convert \frac{a}{b}, \dfrac{a}{b}, \tfrac{a}{b}
    frac_pat = re.compile(r"\\(?:d|t)?frac\s*\{")
    for _ in range(8):
        m = frac_pat.search(s)
        if not m:
            break
        num, idx1 = _read_balanced_braces(s, m.end() - 1)
        while idx1 < len(s) and s[idx1].isspace():
            idx1 += 1
        if idx1 < len(s) and s[idx1] == "{":
            den, idx2 = _read_balanced_braces(s, idx1)
        else:
            den, idx2 = (s[idx1 : idx1 + 1], idx1 + 1) if idx1 < len(s) else ("", idx1)
        num_clean = num.strip()
        den_clean = den.strip()
        is_num_simple = bool(re.match(r"^[A-Za-z0-9_\\]+(?:\([^()]*\))?$", num_clean))
        is_den_simple = bool(re.match(r"^[A-Za-z0-9_\\]+(?:\([^()]*\))?$", den_clean))
        num_fmt = num_clean if is_num_simple else f"({num_clean})"
        den_fmt = den_clean if is_den_simple else f"({den_clean})"
        sep = " / " if ("(" in num_clean or "(" in den_clean) else "/"
        s = s[: m.start()] + f"{num_fmt}{sep}{den_fmt}" + s[idx2:]

    # Convert \sqrt{x} -> √(x)
    sqrt_pat = re.compile(r"\\sqrt\s*\{")
    for _ in range(5):
        m = sqrt_pat.search(s)
        if not m:
            break
        inner, end_idx = _read_balanced_braces(s, m.end() - 1)
        inner_clean = inner.strip()
        rep = f"√{inner_clean}" if len(inner_clean) <= 2 else f"√({inner_clean})"
        s = s[: m.start()] + rep + s[end_idx:]

    # Replace \command symbols
    def _cmd_sub(match: re.Match[str]) -> str:
        name = match.group(1)
        return _LATEX_SYMBOLS.get(name, name)

    s = re.sub(r"\\([A-Za-z]+)", _cmd_sub, s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def latex_to_segments(expr: str) -> list[tuple[str, str]]:
    """
    Convert a LaTeX expression into ('math_text'|'sup'|'sub', text) segments
    so PDF/DOCX exporters render superscripts and subscripts natively without '$' or '{}'.
    """
    cleaned = _preprocess_latex(expr)
    segments: list[tuple[str, str]] = []
    buf: list[str] = []
    idx = 0
    n = len(cleaned)

    def _flush_buf() -> None:
        if buf:
            txt = "".join(buf).replace("{", "").replace("}", "")
            if txt:
                segments.append(("math_text", txt))
            buf.clear()

    while idx < n:
        ch = cleaned[idx]
        if ch in ("^", "_"):
            kind = "sup" if ch == "^" else "sub"
            _flush_buf()
            idx += 1
            while idx < n and cleaned[idx].isspace():
                idx += 1
            if idx < n and cleaned[idx] == "{":
                inner, idx = _read_balanced_braces(cleaned, idx)
                inner_clean = inner.replace("{", "").replace("}", "").strip()
                if inner_clean:
                    segments.append((kind, inner_clean))
            elif idx < n:
                segments.append((kind, cleaned[idx]))
                idx += 1
        elif ch in ("{", "}"):
            idx += 1
        else:
            buf.append(ch)
            idx += 1

    _flush_buf()
    return segments


def latex_to_plain_unicode(expr: str) -> str:
    """Convert a LaTeX expression into clean readable Unicode text (no raw $ or backslash commands)."""
    parts = []
    for kind, val in latex_to_segments(expr):
        if kind == "sup":
            parts.append(f"^{val}" if len(val) > 1 else f"^{val}")
        elif kind == "sub":
            parts.append(f"_{val}")
        else:
            parts.append(val)
    return "".join(parts)


def _tokenize_inline_markdown(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    src = text or ""
    for m in _INLINE_TOKEN_RE.finditer(src):
        if m.start() > pos:
            plain = _strip_stray_markdown(src[pos : m.start()])
            if plain:
                tokens.append(("text", plain))

        if m.group(2) is not None:  # $$...$$
            for kind, val in latex_to_segments(m.group(2)):
                tokens.append((kind, val))
        elif m.group(3) is not None:  # \[...\]
            for kind, val in latex_to_segments(m.group(3)):
                tokens.append((kind, val))
        elif m.group(4) is not None:  # \(...\)
            for kind, val in latex_to_segments(m.group(4)):
                tokens.append((kind, val))
        elif m.group(5) is not None:  # $...$
            inner = m.group(5)
            if _looks_like_currency(inner):
                tokens.append(("text", f"${inner}$"))
            else:
                for kind, val in latex_to_segments(inner):
                    tokens.append((kind, val))
        elif m.group(6) is not None:
            tokens.append(("bold", _strip_stray_markdown(m.group(6))))
        elif m.group(7) is not None:
            tokens.append(("bold", _strip_stray_markdown(m.group(7))))
        elif m.group(8) is not None:
            tokens.append(("italic", _strip_stray_markdown(m.group(8))))
        elif m.group(9) is not None:
            tokens.append(("code", m.group(9)))
        elif m.group(10) is not None:
            tokens.append(("citation", m.group(10)))
        pos = m.end()

    if pos < len(src):
        tail = _strip_stray_markdown(src[pos:])
        if tail:
            tokens.append(("text", tail))
    return tokens


def _to_reportlab_markup(text: str, mono_font: str = "Courier") -> str:
    parts: list[str] = []
    for kind, val in _tokenize_inline_markdown(text):
        escaped = _escape_xml(val).replace("\n", "<br/>")
        if kind == "bold":
            parts.append(f"<b>{escaped}</b>")
        elif kind == "italic":
            parts.append(f"<i>{escaped}</i>")
        elif kind == "code":
            parts.append(f'<font name="{mono_font}">{escaped}</font>')
        elif kind == "citation":
            parts.append(f'<font color="#312E81"><b>{escaped}</b></font>')
        elif kind == "sup":
            parts.append(f"<super>{escaped}</super>")
        elif kind == "sub":
            parts.append(f"<sub>{escaped}</sub>")
        else:
            parts.append(escaped)
    return "".join(parts)


def _append_docx_runs(paragraph: Any, text: str) -> None:
    for kind, val in _tokenize_inline_markdown(text):
        run = paragraph.add_run(val)
        if kind == "bold":
            run.bold = True
        elif kind == "italic":
            run.italic = True
        elif kind == "code":
            run.font.name = "Consolas"
        elif kind == "citation":
            run.bold = True
            run.font.color.rgb = RGBColor(0x31, 0x2E, 0x81)
        elif kind == "sup":
            run.font.superscript = True
        elif kind == "sub":
            run.font.subscript = True


def _parse_markdown_blocks(content: str) -> list[tuple[str, Any]]:
    """
    Parse Markdown & LaTeX content into typed blocks:
      ('heading', (level, text))
      ('equation', expr)
      ('bullet', (indent_level, text))
      ('numbered', (num_label, text))
      ('table', (headers, rows))
      ('para', text)
    """
    lines = (content or "").splitlines()
    blocks: list[tuple[str, Any]] = []
    para_buf: list[str] = []
    tbl_buf: list[str] = []
    eq_buf: list[str] = []
    in_display_eq = False

    def _flush_para() -> None:
        if not para_buf:
            return
        joined = " ".join(ln.strip() for ln in para_buf if ln.strip()).strip()
        if joined:
            blocks.append(("para", joined))
        para_buf.clear()

    def _flush_table() -> None:
        if not tbl_buf:
            return
        parsed_rows: list[list[str]] = []
        for row_line in tbl_buf:
            inner = row_line.strip().strip("|")
            cells = [c.strip() for c in inner.split("|")]
            if cells and all(re.match(r"^:?-{2,}:?$", c.replace(" ", "")) for c in cells if c):
                continue
            if any(cells):
                parsed_rows.append(cells)
        if len(parsed_rows) >= 2:
            max_cols = max(len(r) for r in parsed_rows)
            norm = [r + [""] * (max_cols - len(r)) for r in parsed_rows]
            blocks.append(("table", (norm[0], norm[1:])))
        else:
            blocks.append(("para", " ".join(tbl_buf)))
        tbl_buf.clear()

    for raw_ln in lines:
        s = raw_ln.strip()

        # Multi-line display equation block $$ ... $$
        if in_display_eq:
            if s.endswith("$$"):
                tail_eq = s[:-2].strip()
                if tail_eq:
                    eq_buf.append(tail_eq)
                blocks.append(("equation", " ".join(eq_buf).strip()))
                eq_buf.clear()
                in_display_eq = False
            else:
                if s:
                    eq_buf.append(s)
            continue

        if s.startswith("$$"):
            _flush_table()
            _flush_para()
            if len(s) >= 4 and s.endswith("$$"):
                blocks.append(("equation", s[2:-2].strip()))
            else:
                first_eq = s[2:].strip()
                if first_eq:
                    eq_buf.append(first_eq)
                in_display_eq = True
            continue

        if s.startswith(r"\[") and s.endswith(r"\]") and len(s) >= 4:
            _flush_table()
            _flush_para()
            blocks.append(("equation", s[2:-2].strip()))
            continue

        if not s:
            _flush_table()
            _flush_para()
            continue

        if s.startswith("|") and "|" in s[1:]:
            _flush_para()
            tbl_buf.append(s)
            continue

        _flush_table()

        h_match = re.match(r"^(#{1,6})\s+(.+?)\s*$", s)
        if h_match:
            _flush_para()
            level = len(h_match.group(1))
            blocks.append(("heading", (level, h_match.group(2))))
            continue

        b_match = re.match(r"^(\s*)[-*+•]\s+(.+)$", raw_ln)
        if b_match:
            _flush_para()
            indent_level = min(2, len(b_match.group(1)) // 2)
            blocks.append(("bullet", (indent_level, b_match.group(2).strip())))
            continue

        n_match = re.match(r"^(\s*)(\d+[.)])\s+(.+)$", raw_ln)
        if n_match:
            _flush_para()
            blocks.append(("numbered", (n_match.group(2), n_match.group(3).strip())))
            continue

        para_buf.append(raw_ln)

    if eq_buf:
        blocks.append(("equation", " ".join(eq_buf).strip()))
    _flush_table()
    _flush_para()
    return blocks


class ExportService:
    """Exports StructuredReport objects and comparison tables to PDF, DOCX, and CSV."""

    @staticmethod
    def to_pdf_bytes(report: StructuredReport) -> bytes:
        sans_font, mono_font = _register_unicode_fonts()
        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize=letter,
            rightMargin=48,
            leftMargin=48,
            topMargin=48,
            bottomMargin=48,
        )
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "ScholarTitle",
            parent=styles["Heading1"],
            fontName=sans_font,
            fontSize=17,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=8,
        )
        meta_style = ParagraphStyle(
            "ScholarMeta",
            parent=styles["Normal"],
            fontName=sans_font,
            fontSize=9.5,
            textColor=colors.HexColor("#475569"),
            spaceAfter=6,
        )
        h2_style = ParagraphStyle(
            "ScholarH2",
            parent=styles["Heading2"],
            fontName=sans_font,
            fontSize=13,
            textColor=colors.HexColor("#312E81"),
            spaceBefore=12,
            spaceAfter=6,
        )
        h3_style = ParagraphStyle(
            "ScholarH3",
            parent=styles["Heading3"],
            fontName=sans_font,
            fontSize=11.5,
            textColor=colors.HexColor("#1E293B"),
            spaceBefore=9,
            spaceAfter=4,
        )
        h4_style = ParagraphStyle(
            "ScholarH4",
            parent=styles["Heading4"],
            fontName=sans_font,
            fontSize=10.5,
            textColor=colors.HexColor("#334155"),
            spaceBefore=6,
            spaceAfter=3,
        )
        body_style = ParagraphStyle(
            "ScholarBody",
            parent=styles["Normal"],
            fontName=sans_font,
            fontSize=10,
            leading=14,
            spaceAfter=6,
        )
        eq_style = ParagraphStyle(
            "ScholarEquation",
            parent=body_style,
            fontName=sans_font,
            fontSize=10.5,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#0F172A"),
            backColor=colors.HexColor("#F8FAFC"),
            borderPadding=6,
            spaceBefore=5,
            spaceAfter=8,
        )
        warn_style = ParagraphStyle(
            "ScholarWarn",
            parent=styles["Normal"],
            fontName=sans_font,
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#92400E"),
            backColor=colors.HexColor("#FEF3C7"),
            borderPadding=6,
            spaceAfter=10,
        )

        story: list[Any] = [
            Paragraph(_escape_xml(report.title), title_style),
            Paragraph(
                _escape_xml(
                    f"Project: {report.project_name} | Report Type: {report.report_type}"
                )
                + "<br/>"
                + _escape_xml(f"Documents: {', '.join(report.document_names) or 'None'}"),
                meta_style,
            ),
        ]

        if report.disclaimer:
            story.append(Paragraph(_escape_xml(report.disclaimer), warn_style))

        def _append_pdf_table(headers: list[str], data_rows: list[list[str]]) -> None:
            table_data = [[Paragraph(_to_reportlab_markup(str(h), mono_font), body_style) for h in headers]]
            for r in data_rows:
                table_data.append(
                    [Paragraph(_to_reportlab_markup(str(cell), mono_font), body_style) for cell in r]
                )
            col_width = (letter[0] - 96) / max(1, len(headers))
            t = Table(table_data, colWidths=[col_width] * len(headers), repeatRows=1)
            t.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E0E7FF")),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("PADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            story.append(t)
            story.append(Spacer(1, 10))

        for heading, content in report.sections:
            story.append(Paragraph(_escape_xml(heading), h2_style))
            for btype, payload in _parse_markdown_blocks(content):
                if btype == "heading":
                    lvl, h_txt = payload
                    style = h3_style if lvl <= 3 else h4_style
                    story.append(Paragraph(_to_reportlab_markup(h_txt, mono_font), style))
                elif btype == "equation":
                    eq_markup = _to_reportlab_markup(f"$${payload}$$", mono_font)
                    story.append(Paragraph(eq_markup, eq_style))
                elif btype == "bullet":
                    indent_lvl, item_txt = payload
                    b_style = ParagraphStyle(
                        f"ScholarBullet_{indent_lvl}",
                        parent=body_style,
                        leftIndent=16 + (indent_lvl * 12),
                        firstLineIndent=-10,
                        spaceAfter=4,
                    )
                    story.append(Paragraph(f"&bull; {_to_reportlab_markup(item_txt, mono_font)}", b_style))
                elif btype == "numbered":
                    num_lbl, item_txt = payload
                    n_style = ParagraphStyle(
                        "ScholarNumbered",
                        parent=body_style,
                        leftIndent=18,
                        firstLineIndent=-14,
                        spaceAfter=4,
                    )
                    story.append(
                        Paragraph(
                            f"<b>{_escape_xml(num_lbl)}</b> {_to_reportlab_markup(item_txt, mono_font)}",
                            n_style,
                        )
                    )
                elif btype == "table":
                    headers, rows_list = payload
                    _append_pdf_table(headers, rows_list)
                else:
                    story.append(Paragraph(_to_reportlab_markup(payload, mono_font), body_style))

        for tbl_spec in report.tables:
            rows = tbl_spec.get("rows") or []
            if not rows:
                continue
            story.append(Paragraph(_escape_xml(tbl_spec.get("title", "Table")), h2_style))
            headers = list(rows[0].keys())
            data_rows = [[str(r.get(h, "")) for h in headers] for r in rows]
            _append_pdf_table(headers, data_rows)

        if report.references:
            story.append(Paragraph("References (Derived from Document Metadata)", h2_style))
            for ref in report.references:
                story.append(Paragraph(_to_reportlab_markup(ref, mono_font), body_style))

        doc.build(story)
        return buf.getvalue()

    @staticmethod
    def to_docx_bytes(report: StructuredReport) -> bytes:
        doc = DocxDocument()
        doc.add_heading(report.title, level=0)
        meta = doc.add_paragraph()
        meta.add_run(f"Project: {report.project_name} | Report Type: {report.report_type}\n").bold = True
        meta.add_run(f"Documents: {', '.join(report.document_names) or 'None'}")

        if report.disclaimer:
            p = doc.add_paragraph()
            run = p.add_run(f"NOTICE: {report.disclaimer}")
            run.italic = True

        def _append_docx_table(headers: list[str], data_rows: list[list[str]]) -> None:
            table = doc.add_table(rows=1, cols=len(headers))
            table.style = "Table Grid"
            hdr_cells = table.rows[0].cells
            for idx, h in enumerate(headers):
                hdr_cells[idx].text = ""
                p = hdr_cells[idx].paragraphs[0]
                run = p.add_run(str(h))
                run.bold = True
            for r in data_rows:
                row_cells = table.add_row().cells
                for idx, val in enumerate(r):
                    row_cells[idx].text = ""
                    _append_docx_runs(row_cells[idx].paragraphs[0], str(val))

        for heading, content in report.sections:
            doc.add_heading(heading, level=1)
            for btype, payload in _parse_markdown_blocks(content):
                if btype == "heading":
                    lvl, h_txt = payload
                    docx_lvl = 2 if lvl <= 3 else 3
                    clean_h = "".join(val for _, val in _tokenize_inline_markdown(h_txt))
                    doc.add_heading(clean_h, level=docx_lvl)
                elif btype == "equation":
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    _append_docx_runs(p, f"$${payload}$$")
                elif btype == "bullet":
                    _, item_txt = payload
                    p = doc.add_paragraph(style="List Bullet")
                    _append_docx_runs(p, item_txt)
                elif btype == "numbered":
                    _, item_txt = payload
                    p = doc.add_paragraph(style="List Number")
                    _append_docx_runs(p, item_txt)
                elif btype == "table":
                    headers, rows_list = payload
                    _append_docx_table(headers, rows_list)
                else:
                    p = doc.add_paragraph()
                    _append_docx_runs(p, payload)

        for tbl_spec in report.tables:
            rows = tbl_spec.get("rows") or []
            if not rows:
                continue
            doc.add_heading(tbl_spec.get("title", "Comparison Table"), level=1)
            headers = list(rows[0].keys())
            data_rows = [[str(r.get(h, "")) for h in headers] for r in rows]
            _append_docx_table(headers, data_rows)

        if report.references:
            doc.add_heading("References (Derived from Document Metadata)", level=1)
            for ref in report.references:
                p = doc.add_paragraph()
                _append_docx_runs(p, ref)

        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()

    @staticmethod
    def comparison_rows_to_csv_bytes(rows: list[dict[str, Any]]) -> bytes:
        df = pd.DataFrame(rows)
        return df.to_csv(index=False).encode("utf-8")

    @staticmethod
    def save_export_file(content: bytes, filename: str, exports_dir: Optional[Path] = None) -> Path:
        from config import get_config

        target_dir = exports_dir or get_config().exports_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        safe = Path(filename).name
        out_path = target_dir / safe
        out_path.write_bytes(content)
        return out_path
