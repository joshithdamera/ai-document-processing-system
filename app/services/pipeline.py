import time
import os
import mimetypes
from typing import Dict, Any, List
import cv2
import numpy as np

from app.models.document import DocumentType, DocumentStatus
from app.schemas.document import ExtractionResult, ExtractedFieldCreate
from app.services.ocr.manager import OCRManager
from app.services.ocr.preprocessor import pdf_to_images, ImagePreprocessor
from app.services.ocr.base import OCRResult
from app.services.nlp.classifier import DocumentClassifier
from app.services.nlp.patterns import PatternExtractor
from app.services.nlp.ner_service import NERService


class DocumentProcessingPipeline:
    """
    Full pipeline orchestrator:
    1. Ingestion & Multi-page handling (PDF or image)
    2. Computer Vision preprocessing (deskewing, binarization)
    3. OCR execution (EasyOCR / Tesseract)
    4. Document classification (Invoice, Receipt, ID, Resume, etc.)
    5. Information extraction:
       - Named Entity Recognition (spaCy)
       - Pattern matching (amounts, invoice IDs, dates, contact details)
       - Key-Value pair parsing
    """

    def __init__(self, ocr_engine_name: str = None):
        self.ocr_engine = OCRManager.get_engine(ocr_engine_name)
        self.ner_service = NERService()

    def process_file(self, file_path: str, document_id: str) -> ExtractionResult:
        start_time = time.time()
        mime_type, _ = mimetypes.guess_type(file_path)

        images: List[np.ndarray] = []
        if file_path.lower().endswith(".pdf") or mime_type == "application/pdf":
            images = pdf_to_images(file_path)
        else:
            img = ImagePreprocessor.load_image(file_path)
            images = [img]

        # Process each page with OCR
        full_text_pages = []
        all_blocks = []
        for idx, img in enumerate(images, start=1):
            page_ocr: OCRResult = self.ocr_engine.extract_text(img, page_number=idx)
            full_text_pages.append(page_ocr.full_text)
            all_blocks.extend(page_ocr.blocks)

        combined_raw_text = "\n\n".join(full_text_pages)

        # 1. Document Classification
        doc_type, classification_conf = DocumentClassifier.classify(combined_raw_text)

        # 2. Extract Patterns (RegEx)
        extracted_patterns = PatternExtractor.extract_all(combined_raw_text)
        kv_pairs = PatternExtractor.extract_key_values(combined_raw_text)

        # 3. Extract NER Entities
        entities = self.ner_service.extract_entities(combined_raw_text)

        # 4. Consolidate into structured data and field list
        structured_data: Dict[str, Any] = {
            "document_type": doc_type.value,
            "patterns": extracted_patterns,
            "key_value_pairs": kv_pairs,
            "entities": entities
        }

        # Build ExtractedField records with bounding box matching where available
        fields: List[ExtractedFieldCreate] = []

        # Add pattern matches as formal fields
        for field_name, values in extracted_patterns.items():
            for val in values:
                matched_bbox = self._find_matching_bbox(val, all_blocks)
                fields.append(
                    ExtractedFieldCreate(
                        field_name=field_name,
                        field_value=val,
                        field_type="PATTERN",
                        confidence=0.92,
                        bounding_box=matched_bbox.dict() if matched_bbox else None,
                        page_number=matched_bbox.page_number if matched_bbox else 1
                    )
                )

        # Add recognized Named Entities
        for ent in entities:
            matched_bbox = self._find_matching_bbox(ent["text"], all_blocks)
            fields.append(
                ExtractedFieldCreate(
                    field_name=ent["label"],
                    field_value=ent["text"],
                    field_type=ent["label"],
                    confidence=ent["confidence"],
                    bounding_box=matched_bbox.dict() if matched_bbox else None,
                    page_number=matched_bbox.page_number if matched_bbox else 1
                )
            )

        elapsed_seconds = round(time.time() - start_time, 3)

        return ExtractionResult(
            document_id=document_id,
            status=DocumentStatus.COMPLETED,
            doc_type=doc_type,
            classification_confidence=classification_conf,
            raw_text=combined_raw_text,
            structured_data=structured_data,
            fields=fields,
            processing_time_seconds=elapsed_seconds
        )

    def _find_matching_bbox(self, text_snippet: str, blocks: list):
        """
        Locates the first OCR bounding box that matches or contains the snippet.
        """
        snippet_clean = text_snippet.lower().strip()
        for block in blocks:
            if snippet_clean in block.text.lower() or block.text.lower() in snippet_clean:
                return block
        return None
