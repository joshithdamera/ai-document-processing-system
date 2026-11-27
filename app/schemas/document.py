from typing import Optional, List, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field
from app.models.enums import DocumentStatus, DocumentType


class BoundingBox(BaseModel):
    xmin: float
    ymin: float
    xmax: float
    ymax: float


class ExtractedFieldCreate(BaseModel):
    field_name: str
    field_value: str
    field_type: Optional[str] = None
    confidence: float = 1.0
    bounding_box: Optional[Dict[str, Any]] = None
    page_number: int = 1


class ExtractedFieldResponse(BaseModel):
    id: str
    field_name: str
    field_value: str
    field_type: Optional[str]
    confidence: float
    bounding_box: Optional[Dict[str, Any]]
    page_number: int
    created_at: datetime

    class Config:
        from_attributes = True


class DocumentResponse(BaseModel):
    id: str
    original_filename: str
    file_size_bytes: int
    mime_type: str
    status: DocumentStatus
    doc_type: DocumentType
    classification_confidence: float
    ocr_engine_used: Optional[str]
    processing_time_seconds: Optional[float]
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class DocumentDetailResponse(DocumentResponse):
    raw_text: Optional[str]
    structured_data: Optional[Dict[str, Any]]
    extracted_fields: List[ExtractedFieldResponse] = []
    error_message: Optional[str] = None


class ExtractionResult(BaseModel):
    document_id: str
    status: DocumentStatus
    doc_type: DocumentType
    classification_confidence: float
    raw_text: str
    structured_data: Dict[str, Any]
    fields: List[ExtractedFieldCreate]
    processing_time_seconds: float
