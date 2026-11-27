from typing import Optional
import os
import tempfile
import aiofiles
from fastapi import APIRouter, UploadFile, File, Query, HTTPException, status
from app.schemas.document import ExtractionResult
from app.services.pipeline import DocumentProcessingPipeline

router = APIRouter()


@router.post("/direct", response_model=ExtractionResult)
async def extract_direct(
    file: UploadFile = File(...),
    ocr_engine: Optional[str] = Query(None, description="easyocr or tesseract")
):
    """
    Direct stateless extraction endpoint:
    Processes the uploaded file in-memory/temp without persisting to database.
    Ideal for real-time microservices and external system integrations.
    """
    file_ext = os.path.splitext(file.filename)[1].lower()
    allowed_exts = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp"}
    if file_ext not in allowed_exts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{file_ext}'. Allowed: {', '.join(allowed_exts)}"
        )

    content = await file.read()
    with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        pipeline = DocumentProcessingPipeline(ocr_engine_name=ocr_engine)
        result = pipeline.process_file(tmp_path, document_id="direct-extraction")
        return result
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
