import pytest
from httpx import AsyncClient, ASGITransport
import os

# Set SQLite mode for test execution
os.environ["USE_SQLITE"] = "true"

from app.main import app


@pytest.mark.asyncio
async def test_health_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "default_ocr_engine" in data
