from typing import List, Optional
import os
import uuid
import aiofiles
from fastapi import APIRouter, Depends, UploadFile, File, BackgroundTasks, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete

from app.core.database import get_db
from app.core.config import settings
from app.models.document import Document, DocumentStatus, ExtractedField
from app.schemas.document import DocumentResponse, DocumentDetailResponse
from app.services.pipeline import DocumentProcessingPipeline

router = APIRouter()


async def process_document_background(document_id: str, file_path: str, ocr_engine: Optional[str] = None):
    """
    Background worker task to run OCR and NLP extraction and persist to database.
    """
    from app.core.database import AsyncSessionLocal
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(Document).where(Document.id == document_id))
        doc = result.scalar_one_or_none()
        if not doc:
            return

        try:
            doc.status = DocumentStatus.PROCESSING
            await session.commit()

            pipeline = DocumentProcessingPipeline(ocr_engine_name=ocr_engine)
            extraction_result = pipeline.process_file(file_path, document_id)

            # Update document state
            doc.status = DocumentStatus.COMPLETED
            doc.doc_type = extraction_result.doc_type
            doc.classification_confidence = extraction_result.classification_confidence
            doc.raw_text = extraction_result.raw_text
            doc.structured_data = extraction_result.structured_data
            doc.processing_time_seconds = extraction_result.processing_time_seconds
            doc.ocr_engine_used = ocr_engine or settings.DEFAULT_OCR_ENGINE

            # Insert extracted fields
            for f in extraction_result.fields:
                field_entry = ExtractedField(
                    document_id=document_id,
                    field_name=f.field_name,
                    field_value=f.field_value,
                    field_type=f.field_type,
                    confidence=f.confidence,
                    bounding_box=f.bounding_box,
                    page_number=f.page_number
                )
                session.add(field_entry)

            await session.commit()
        except Exception as e:
            await session.rollback()
            doc.status = DocumentStatus.FAILED
            doc.error_message = str(e)
            await session.commit()


@router.post("/upload", response_model=DocumentResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    sync: bool = Query(False, description="Process synchronously and wait for result"),
    ocr_engine: Optional[str] = Query(None, description="Select OCR engine: easyocr or tesseract"),
    db: AsyncSession = Depends(get_db)
):
    """
    Upload a scanned document, image, or PDF for automated information extraction.
    """
    file_ext = os.path.splitext(file.filename)[1].lower()
    allowed_exts = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp"}
    if file_ext not in allowed_exts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{file_ext}'. Allowed: {', '.join(allowed_exts)}"
        )

    doc_id = str(uuid.uuid4())
    unique_filename = f"{doc_id}{file_ext}"
    saved_path = os.path.join(settings.UPLOAD_DIR, unique_filename)

    content = await file.read()
    file_size = len(content)

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if file_size > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB}MB"
        )

    async with aiofiles.open(saved_path, "wb") as out_file:
        await out_file.write(content)

    new_doc = Document(
        id=doc_id,
        filename=unique_filename,
        original_filename=file.filename,
        file_path=saved_path,
        file_size_bytes=file_size,
        mime_type=file.content_type or "application/octet-stream",
        status=DocumentStatus.PENDING,
        ocr_engine_used=ocr_engine or settings.DEFAULT_OCR_ENGINE
    )
    db.add(new_doc)
    await db.commit()
    await db.refresh(new_doc)

    if sync:
        await process_document_background(doc_id, saved_path, ocr_engine)
        await db.refresh(new_doc)
    else:
        background_tasks.add_task(process_document_background, doc_id, saved_path, ocr_engine)

    return new_doc


@router.get("/", response_model=List[DocumentResponse])
async def list_documents(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    status_filter: Optional[DocumentStatus] = None,
    db: AsyncSession = Depends(get_db)
):
    """
    List uploaded documents with optional filtering.
    """
    stmt = select(Document)
    if status_filter:
        stmt = stmt.where(Document.status == status_filter)
    stmt = stmt.order_by(Document.created_at.desc()).offset(skip).limit(limit)

    result = await db.execute(stmt)
    return result.scalars().all()


@router.get("/{document_id}", response_model=DocumentDetailResponse)
async def get_document(document_id: str, db: AsyncSession = Depends(get_db)):
    """
    Retrieve document processing status, raw text, and extracted fields.
    """
    stmt = select(Document).where(Document.id == document_id)
    result = await db.execute(stmt)
    doc = result.scalar_one_or_none()

    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return doc


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: str, db: AsyncSession = Depends(get_db)):
    """
    Delete document record and associated disk file.
    """
    stmt = select(Document).where(Document.id == document_id)
    result = await db.execute(stmt)
    doc = result.scalar_one_or_none()

    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    if os.path.exists(doc.file_path):
        try:
            os.remove(doc.file_path)
        except OSError:
            pass

    await db.delete(doc)
    await db.commit()
    return None
