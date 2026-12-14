"""Tests for PDF extraction, validation, metadata, and OCR fallback."""

from __future__ import annotations

from pathlib import Path
from PIL import Image

from core.ocr_processor import OCRProcessor
from core.pdf_processor import PDFProcessor
from tests.conftest import create_sample_pdf, create_scanned_image_pdf


class _FakeOCR(OCRProcessor):
    def __init__(self, text_to_return: str = "OCR extracted scanned methodology text", err: str = "") -> None:
        super().__init__(tesseract_cmd="")
        self._text = text_to_return
        self._err = err

    def is_available(self) -> bool:
        return not bool(self._err)

    def extract_text_from_image(self, image: Image.Image, lang: str = "eng") -> tuple[str, str]:
        return self._text, self._err


def test_pdf_validation_rejects_invalid_and_empty():
    ok, msg = PDFProcessor.validate_pdf_bytes(b"")
    assert not ok
    assert "empty" in msg.lower()

    ok, msg = PDFProcessor.validate_pdf_bytes(b"not a pdf header")
    assert not ok
    assert "valid pdf" in msg.lower()


def test_pdf_extraction_preserves_pages_and_metadata(tmp_path: Path):
    pdf_path = create_sample_pdf(
        tmp_path / "sample.pdf",
        pages_text=[
            "Title Line\nAbstract\nWe propose Method X in 2024.\n1. Introduction\nBackground info.",
            "Page two methodology details and evaluation results.",
        ],
        title="Method X Paper",
        author="Jane Doe",
    )
    processor = PDFProcessor(ocr_processor=_FakeOCR())
    extracted = processor.extract(pdf_path)

    assert extracted.page_count == 2
    assert extracted.title == "Method X Paper"
    assert extracted.authors == "Jane Doe"
    assert extracted.publication_year == "2024"
    assert extracted.pages[0].page_number == 1
    assert "Method X" in extracted.pages[0].text
    assert extracted.pages[1].page_number == 2
    assert "Page two methodology" in extracted.pages[1].text
    assert extracted.ocr_pages_count == 0


def test_scanned_pdf_triggers_ocr_fallback(tmp_path: Path):
    scanned_pdf = create_scanned_image_pdf(tmp_path / "scanned.pdf")
    processor = PDFProcessor(ocr_processor=_FakeOCR("OCR recovered text from scanned page 1"))
    extracted = processor.extract(scanned_pdf)

    assert extracted.page_count == 1
    assert extracted.ocr_pages_count == 1
    assert extracted.pages[0].used_ocr is True
    assert "OCR recovered text" in extracted.pages[0].text


def test_ocr_failure_handled_gracefully(tmp_path: Path):
    scanned_pdf = create_scanned_image_pdf(tmp_path / "scanned_fail.pdf")
    processor = PDFProcessor(ocr_processor=_FakeOCR(text_to_return="", err="Tesseract binary missing"))
    extracted = processor.extract(scanned_pdf)

    assert extracted.page_count == 1
    assert extracted.ocr_pages_count == 0
    assert len(extracted.warnings) == 1
    assert "Tesseract binary missing" in extracted.warnings[0]
