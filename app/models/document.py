from datetime import datetime
from sqlalchemy import (
    Column,
    String,
    Integer,
    Float,
    DateTime,
    Enum,
    ForeignKey,
    Text,
    JSON
)
from sqlalchemy.orm import relationship
import uuid
from app.core.database import Base
from app.models.enums import DocumentStatus, DocumentType


class Document(Base):
    __tablename__ = "documents"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    filename = Column(String(255), nullable=False)
    original_filename = Column(String(255), nullable=False)
    file_path = Column(String(512), nullable=False)
    file_size_bytes = Column(Integer, nullable=False)
    mime_type = Column(String(64), nullable=False)
    
    # Processing Metadata
    status = Column(Enum(DocumentStatus), default=DocumentStatus.PENDING, index=True)
    doc_type = Column(Enum(DocumentType), default=DocumentType.GENERIC, index=True)
    classification_confidence = Column(Float, default=0.0)
    ocr_engine_used = Column(String(32), nullable=True)
    processing_time_seconds = Column(Float, nullable=True)
    error_message = Column(Text, nullable=True)

    # Raw extracted text
    raw_text = Column(Text, nullable=True)
    structured_data = Column(JSON, nullable=True)  # Key-Value extracted dictionary

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    # Relationships
    extracted_fields = relationship(
        "ExtractedField",
        back_populates="document",
        cascade="all, delete-orphan",
        lazy="selectin"
    )


class ExtractedField(Base):
    __tablename__ = "extracted_fields"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    document_id = Column(String(36), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    
    field_name = Column(String(128), nullable=False, index=True)
    field_value = Column(Text, nullable=False)
    field_type = Column(String(64), nullable=True)  # e.g., "DATE", "MONEY", "PERSON", "ORG", "ID"
    confidence = Column(Float, default=1.0)
    
    # Bounding Box / Spatial Coordinates (normalized: xmin, ymin, xmax, ymax)
    bounding_box = Column(JSON, nullable=True)
    page_number = Column(Integer, default=1)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    document = relationship("Document", back_populates="extracted_fields")
