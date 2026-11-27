# AI Document Processing & Information Extraction System

A scalable, production-grade AI Document Ingestion and Information Extraction system built with **FastAPI**, **OCR (EasyOCR & Tesseract)**, **NLP (spaCy & Hugging Face)**, and **PostgreSQL**, fully containerized via **Docker**.

---

## 🌟 Key Highlights & Architecture

- **Multi-Format Ingestion**: Ingests multi-page PDFs, TIFFs, PNGs, and JPEGs.
- **Computer Vision Preprocessing (OpenCV)**:
  - Text deskewing using minimum bounding rectangle detection.
  - Denoising via bilateral filtering.
  - Adaptive thresholding (Otsu's binarization) to enhance degraded scans.
- **Dual OCR Engine**:
  - **EasyOCR**: Deep-learning based text detection with bounding coordinates.
  - **Tesseract OCR**: High-speed OCR with confidence-scored word tokens.
- **Intelligent Information Extraction**:
  - **Document Classification**: Identifies document categories (`INVOICE`, `RECEIPT`, `ID_CARD`, `RESUME`, `CONTRACT`).
  - **Named Entity Recognition (NER)**: Detects persons, organizations, locations, monetary amounts via spaCy.
  - **High-Precision Pattern Matching**: Extracts dates, invoice numbers, tax IDs, emails, and totals.
  - **Key-Value Pair Extraction**: Automatically parses colon-delimited and tabular field associations.
  - **Spatial Bounding Boxes**: Maps extracted entity values to coordinates on the document canvas.
- **Asynchronous Storage**: Stores document metadata, raw OCR text, and normalized fields in PostgreSQL via async SQLAlchemy.

```
                              ┌─────────────────────────────────────┐
                              │     Client / Upload Interface       │
                              └──────────────────┬──────────────────┘
                                                 │ Multi-part upload
                                                 ▼
                              ┌─────────────────────────────────────┐
                              │     FastAPI Ingestion Gateway       │
                              └──────────────────┬──────────────────┘
                                                 │
                                                 ▼
 ┌───────────────────────────────────────────────────────────────────────────────────────┐
 │                            Asynchronous Extraction Pipeline                           │
 │                                                                                       │
 │   ┌───────────────────────┐        ┌───────────────────────┐        ┌──────────────┐  │
 │   │ OpenCV Preprocessing  │  ───►  │  OCR Engine Selection │  ───►  │ NLP & NER    │  │
 │   │ (Deskew, Denoise)     │        │  (EasyOCR/Tesseract)  │        │ (spaCy/Regex)│  │
 │   └───────────────────────┘        └───────────────────────┘        └──────┬───────┘  │
 └────────────────────────────────────────────────────────────────────────────┼──────────┘
                                                                              │
                                                                              ▼
                              ┌─────────────────────────────────────┐
                              │  PostgreSQL (JSONB + Relational)     │
                              │  - Raw Text & Classification        │
                              │  - Extracted Fields & Coordinates   │
                              └─────────────────────────────────────┘
```

---

## 🚀 Quickstart with Docker Compose

1. **Clone and enter the directory**:
   ```bash
   cd "AI Document Processing"
   ```

2. **Start the containers** (FastAPI app + PostgreSQL + Streamlit UI):
   ```bash
   docker compose up --build
   ```

3. **Access the Interfaces**:
   - **Streamlit Web UI**: [http://localhost:8501](http://localhost:8501)
   - **Interactive Swagger API**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 🖥️ Running the Streamlit UI Locally

To launch the Streamlit frontend independently:
```bash
streamlit run streamlit_app.py
```
This opens the browser dashboard where you can:
- Drag-and-drop any PDF or image scan.
- Toggle between **EasyOCR** and **Tesseract** engines on the fly.
- View real-time **spatial bounding box overlays** on top of the document canvas.
- Inspect structured key-value pairs, document category badges, and download extracted JSON.

---

## 🛠️ Local Development Setup

1. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

3. **Configure Environment Variables**:
   ```bash
   cp .env.example .env
   # Set USE_SQLITE=true if you want to test without a running Postgres instance:
   export USE_SQLITE=true
   ```

4. **Launch the FastAPI Server**:
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```

---

## 📡 API Endpoints Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check |
| `POST` | `/api/v1/documents/upload` | Upload document, trigger asynchronous OCR & extraction |
| `GET` | `/api/v1/documents/` | List all processed documents with pagination |
| `GET` | `/api/v1/documents/{document_id}` | Retrieve document metadata, raw OCR text, and extracted fields |
| `DELETE` | `/api/v1/documents/{document_id}` | Delete document and associated records |
| `POST` | `/api/v1/extraction/direct` | Stateless direct extraction (in-memory, returns JSON immediately) |

### Example cURL: Direct Extraction

```bash
curl -X POST "http://localhost:8000/api/v1/extraction/direct" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample_invoice.pdf"
```

---

## 🧪 Running Automated Tests

```bash
pytest tests/ -v
```
