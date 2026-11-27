from fastapi import APIRouter
from app.api.v1.endpoints import documents, extraction

api_router = APIRouter()
api_router.include_router(documents.router, prefix="/documents", tags=["Documents"])
api_router.include_router(extraction.router, prefix="/extraction", tags=["Extraction"])
