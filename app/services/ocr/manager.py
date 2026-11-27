from typing import List
import logging
from app.core.config import settings
from app.services.ocr.base import BaseOCREngine
from app.services.ocr.easyocr_engine import EasyOCREngine
from app.services.ocr.tesseract_engine import TesseractEngine

logger = logging.getLogger(__name__)


class OCRManager:
    """
    Factory & Manager to provide the selected or fallback OCR engine.
    """

    _engine_instance: BaseOCREngine = None

    @classmethod
    def get_engine(cls, engine_name: str = None) -> BaseOCREngine:
        engine_type = (engine_name or settings.DEFAULT_OCR_ENGINE).lower()

        if engine_type == "easyocr":
            try:
                return EasyOCREngine(
                    languages=settings.ocr_lang_list,
                    gpu=settings.ENABLE_GPU
                )
            except Exception as e:
                logger.warning(f"Failed to load EasyOCR ({e}), attempting Tesseract fallback...")
                return TesseractEngine(languages=settings.OCR_LANGUAGES)

        elif engine_type == "tesseract":
            try:
                return TesseractEngine(languages=settings.OCR_LANGUAGES)
            except Exception as e:
                logger.warning(f"Failed to load Tesseract ({e}), attempting EasyOCR fallback...")
                return EasyOCREngine(
                    languages=settings.ocr_lang_list,
                    gpu=settings.ENABLE_GPU
                )

        raise ValueError(f"Unsupported OCR engine requested: {engine_type}")
