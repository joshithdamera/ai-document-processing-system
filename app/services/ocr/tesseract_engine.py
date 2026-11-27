from typing import Any, List
import numpy as np
import logging
from app.services.ocr.base import BaseOCREngine, OCRResult, TextBlock
from app.services.ocr.preprocessor import ImagePreprocessor

logger = logging.getLogger(__name__)


class TesseractEngine(BaseOCREngine):
    """
    Tesseract OCR implementation using pytesseract.
    """

    def __init__(self, languages: str = "eng"):
        self.languages = languages
        self._check_tesseract()

    def _check_tesseract(self):
        try:
            import pytesseract
            # Test if tesseract binary is accessible
            pytesseract.get_tesseract_version()
            self._available = True
        except Exception as e:
            logger.warning(f"PyTesseract not available or tesseract binary missing: {e}")
            self._available = False

    def extract_text(self, image_data: Any, page_number: int = 1) -> OCRResult:
        if not self._available:
            raise RuntimeError("Tesseract binary is not installed on this system.")

        import pytesseract
        import cv2

        _, preprocessed = ImagePreprocessor.preprocess_pipeline(image_data)
        h, w = preprocessed.shape[:2]

        data = pytesseract.image_to_data(
            preprocessed,
            lang=self.languages,
            output_type=pytesseract.Output.DICT
        )

        blocks: List[TextBlock] = []
        words = []
        confidences = []

        n_boxes = len(data["text"])
        for i in range(n_boxes):
            text = data["text"][i].strip()
            conf = float(data["conf"][i])

            if text and conf > 0:
                words.append(text)
                norm_conf = conf / 100.0
                confidences.append(norm_conf)

                x = data["left"][i]
                y = data["top"][i]
                bw = data["width"][i]
                bh = data["height"][i]

                blocks.append(
                    TextBlock(
                        text=text,
                        confidence=round(norm_conf, 4),
                        bbox={
                            "xmin": round(x / w, 4),
                            "ymin": round(y / h, 4),
                            "xmax": round((x + bw) / w, 4),
                            "ymax": round((y + bh) / h, 4)
                        },
                        page_number=page_number
                    )
                )

        full_text = " ".join(words)
        avg_conf = float(np.mean(confidences)) if confidences else 0.0

        return OCRResult(
            full_text=full_text,
            blocks=blocks,
            engine_name="tesseract",
            average_confidence=round(avg_conf, 4),
            total_words=len(words)
        )
