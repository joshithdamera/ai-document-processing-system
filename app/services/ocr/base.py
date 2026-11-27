from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from pydantic import BaseModel


class TextBlock(BaseModel):
    text: str
    confidence: float
    bbox: Dict[str, float]  # {"xmin": ..., "ymin": ..., "xmax": ..., "ymax": ...}
    page_number: int = 1


class OCRResult(BaseModel):
    full_text: str
    blocks: List[TextBlock]
    engine_name: str
    average_confidence: float
    total_words: int


class BaseOCREngine(ABC):
    """
    Abstract Interface for OCR Engines (EasyOCR, Tesseract, etc.)
    """

    @abstractmethod
    def extract_text(self, image_data: Any, page_number: int = 1) -> OCRResult:
        pass
