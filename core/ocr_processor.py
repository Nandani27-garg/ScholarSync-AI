"""OCR processor using Tesseract and Pillow for scanned PDF pages."""

from __future__ import annotations

import logging
from typing import Optional

from PIL import Image, ImageOps

from config import get_config

logger = logging.getLogger(__name__)


class OCRProcessor:
    """Runs Tesseract OCR on rendered PDF page images with graceful fallback."""

    def __init__(self, tesseract_cmd: Optional[str] = None) -> None:
        self._explicit_cmd = tesseract_cmd
        self.tesseract_cmd = tesseract_cmd if tesseract_cmd is not None else get_config().tesseract_cmd

    def resolve_cmd(self) -> str:
        if self._explicit_cmd is not None:
            return self._explicit_cmd
        resolved = get_config().tesseract_cmd
        self.tesseract_cmd = resolved
        return resolved

    def is_available(self) -> bool:
        try:
            import pytesseract

            cmd = self.resolve_cmd()
            if cmd:
                pytesseract.pytesseract.tesseract_cmd = cmd
            _ = pytesseract.get_tesseract_version()
            return True
        except Exception:
            return False

    def extract_text_from_image(self, image: Image.Image, lang: str = "eng") -> tuple[str, str]:
        """
        Extract text from a PIL image.

        Returns:
            (extracted_text, error_message)
        """
        try:
            import pytesseract

            cmd = self.resolve_cmd()
            if cmd:
                pytesseract.pytesseract.tesseract_cmd = cmd

            # Light preprocessing improves OCR accuracy on academic scans
            gray = ImageOps.grayscale(image)
            text = pytesseract.image_to_string(gray, lang=lang)
            return text.strip(), ""
        except Exception as exc:
            msg = f"OCR failed: {exc}"
            logger.warning(msg)
            return "", msg
