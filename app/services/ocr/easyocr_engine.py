from typing import Any, List
import numpy as np
import logging
from app.services.ocr.base import BaseOCREngine, OCRResult, TextBlock
from app.services.ocr.preprocessor import ImagePreprocessor

logger = logging.getLogger(__name__)


class EasyOCREngine(BaseOCREngine):
    """
    EasyOCR implementation with deep learning recognition and bounding box extraction.
    """

    def __init__(self, languages: List[str] = None, gpu: bool = False):
        self.languages = languages or ["en"]
        self.gpu = gpu
        self.reader = None
        self._init_reader()

    def _init_reader(self):
        try:
            import easyocr
            self.reader = easyocr.Reader(self.languages, gpu=self.gpu)
        except Exception as e:
            logger.warning(f"EasyOCR initialization deferred or failed: {e}")
            self.reader = None

    def extract_text(self, image_data: Any, page_number: int = 1) -> OCRResult:
        if self.reader is None:
            self._init_reader()
            if self.reader is None:
                raise RuntimeError("EasyOCR is not available or dependencies missing.")

        _, preprocessed = ImagePreprocessor.preprocess_pipeline(image_data)
        h, w = preprocessed.shape[:2]

        results = self.reader.readtext(preprocessed)
        blocks: List[TextBlock] = []
        words = []
        confidences = []

        for item in results:
            # item: (bbox_coords, text, confidence)
            bbox, text, conf = item
            text = text.strip()
            if not text:
                continue

            words.append(text)
            confidences.append(conf)

            # bbox is 4 points: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            pts = np.array(bbox)
            xmin = float(np.min(pts[:, 0])) / w
            ymin = float(np.min(pts[:, 1])) / h
            xmax = float(np.max(pts[:, 0])) / w
            ymax = float(np.max(pts[:, 1])) / h

            blocks.append(
                TextBlock(
                    text=text,
                    confidence=round(float(conf), 4),
                    bbox={
                        "xmin": round(max(0.0, min(1.0, xmin)), 4),
                        "ymin": round(max(0.0, min(1.0, ymin)), 4),
                        "xmax": round(max(0.0, min(1.0, xmax)), 4),
                        "ymax": round(max(0.0, min(1.0, ymax)), 4),
                    },
                    page_number=page_number
                )
            )

        full_text = " ".join(words)
        avg_conf = float(np.mean(confidences)) if confidences else 0.0

        return OCRResult(
            full_text=full_text,
            blocks=blocks,
            engine_name="easyocr",
            average_confidence=round(avg_conf, 4),
            total_words=len(words)
        )
