from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.core.database import init_db
from app.api.v1.router import api_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize DB tables on startup
    try:
        await init_db()
    except Exception as e:
        print(f"Database initialization warning (ensure Postgres is running): {e}")
    yield


app = FastAPI(
    title=settings.APP_NAME,
    description="Real-time AI Document Processing & Information Extraction System using OCR, NER, and FastAPI",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for frontend / external clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix=settings.API_V1_PREFIX)


@app.get("/health", tags=["Health"])
async def health_check():
    return {
        "status": "healthy",
        "app_name": settings.APP_NAME,
        "default_ocr_engine": settings.DEFAULT_OCR_ENGINE,
        "api_version": "v1"
    }
