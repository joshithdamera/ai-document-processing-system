import streamlit as st
import requests
import json
import io
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw

# Page configuration
st.set_page_config(
    page_title="AI Document Intelligence & Information Extraction",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border-radius: 8px;
        padding: 16px;
        border-left: 5px solid #3B82F6;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-invoice { background-color: #DBEAFE; color: #1E40AF; }
    .badge-receipt { background-color: #DCFCE7; color: #166534; }
    .badge-id { background-color: #FEF3C7; color: #92400E; }
    .badge-resume { background-color: #F3E8FF; color: #6B21A8; }
    .badge-contract { background-color: #FEE2E2; color: #991B1B; }
    .badge-generic { background-color: #F1F5F9; color: #475569; }
</style>
""", unsafe_allow_html=True)

# Sidebar configuration
with st.sidebar:
    st.image("https://img.icons8.com/color/96/artificial-intelligence.png", width=64)
    st.title("Settings")
    
    api_url = st.text_input(
        "FastAPI Backend URL",
        value=os.getenv("API_URL", "http://localhost:8000"),
        help="URL of the running FastAPI server"
    )
    
    ocr_engine = st.selectbox(
        "OCR Engine",
        options=["easyocr", "tesseract"],
        index=0,
        help="Select OCR technology for text and spatial extraction"
    )
    
    show_boxes = st.checkbox("Overlay Spatial Bounding Boxes", value=True)
    box_color = st.color_picker("Bounding Box Color", "#E11D48")
    
    st.divider()
    st.markdown("### Supported Documents")
    st.markdown("- 🧾 **Invoices & Receipts**")
    st.markdown("- 🪪 **Identity Cards & Passports**")
    st.markdown("- 📄 **Resumes & CVs**")
    st.markdown("- 📜 **Contracts & Agreements**")


def draw_bounding_boxes(image: Image.Image, fields: list, color: str) -> Image.Image:
    """Draws normalized bounding boxes on the document preview"""
    img_draw = image.copy()
    draw = ImageDraw.Draw(img_draw)
    width, height = img_draw.size

    for f in fields:
        bbox = f.get("bounding_box")
        if bbox:
            # Check if bbox has normalized coords
            xmin = bbox.get("xmin", 0.0) * width
            ymin = bbox.get("ymin", 0.0) * height
            xmax = bbox.get("xmax", 1.0) * width
            ymax = bbox.get("ymax", 1.0) * height

            # Draw rectangle
            draw.rectangle([xmin, ymin, xmax, ymax], outline=color, width=3)
            # Label background & text
            label = f.get("field_name", "")
            if label:
                draw.text((xmin, max(0, ymin - 12)), label, fill=color)

    return img_draw


# Main UI Header
st.markdown('<div class="main-header">📄 AI Document Processing & Information Extraction</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Upload scans, PDFs, or images to extract structured key-value pairs, entities, and spatial coordinates in real time.</div>', unsafe_allow_html=True)

# File uploader
uploaded_file = st.file_uploader(
    "Choose a document (PDF, PNG, JPG, TIFF, BMP)",
    type=["pdf", "png", "jpg", "jpeg", "tiff", "bmp"],
    help="Upload scanned documents or invoice images"
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    file_name = uploaded_file.name

    col_btn, col_info = st.columns([1, 4])
    with col_btn:
        process_btn = st.button("🚀 Extract Information", type="primary", use_container_width=True)

    if process_btn:
        with st.spinner("Processing document through OCR, NER, and Pattern Extraction pipeline..."):
            try:
                # Call FastAPI direct extraction endpoint
                files = {"file": (file_name, file_bytes, uploaded_file.type)}
                params = {"ocr_engine": ocr_engine}
                response = requests.post(
                    f"{api_url}/api/v1/extraction/direct",
                    files=files,
                    params=params,
                    timeout=120
                )

                if response.status_code == 200:
                    data = response.json()
                    st.session_state["extraction_result"] = data
                    st.session_state["uploaded_file_bytes"] = file_bytes
                    st.session_state["uploaded_file_name"] = file_name
                    st.success("Extraction Completed Successfully!")
                else:
                    st.error(f"API Error ({response.status_code}): {response.text}")
            except requests.exceptions.ConnectionError:
                st.error(f"Could not connect to FastAPI server at `{api_url}`. Make sure the server is running.")
            except Exception as e:
                st.error(f"An unexpected error occurred: {str(e)}")

# Display results if available in session
if "extraction_result" in st.session_state:
    res = st.session_state["extraction_result"]
    doc_type = res.get("doc_type", "GENERIC")
    confidence = res.get("classification_confidence", 0.0)
    processing_time = res.get("processing_time_seconds", 0.0)
    fields = res.get("fields", [])
    raw_text = res.get("raw_text", "")
    structured_data = res.get("structured_data", {})

    st.divider()

    # Top Metrics Banner
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"**Document Type**")
        st.markdown(f"<span class='badge badge-{doc_type.lower()}'>{doc_type}</span>", unsafe_allow_html=True)
    with m2:
        st.metric("Classification Confidence", f"{confidence * 100:.1f}%")
    with m3:
        st.metric("Fields Identified", len(fields))
    with m4:
        st.metric("Processing Latency", f"{processing_time:.2f}s")

    st.markdown("<br>", unsafe_allow_html=True)

    # Main Visual and Extracted Data Split
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.subheader("🖼️ Document Preview")
        file_bytes = st.session_state.get("uploaded_file_bytes")
        file_name = st.session_state.get("uploaded_file_name", "")

        try:
            if file_name.lower().endswith(".pdf"):
                st.info("PDF document preview is active. Showing extracted bounding fields.")
            else:
                pil_image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
                if show_boxes and fields:
                    annotated_image = draw_bounding_boxes(pil_image, fields, box_color)
                    st.image(annotated_image, caption="Annotated Document with Bounding Boxes", use_column_width=True)
                else:
                    st.image(pil_image, caption="Original Document", use_column_width=True)
        except Exception as e:
            st.warning(f"Could not render image preview: {e}")

    with col_right:
        st.subheader("📋 Extracted Information")
        tab1, tab2, tab3 = st.tabs(["Structured Fields", "Raw OCR Text", "JSON Payload"])

        with tab1:
            if fields:
                table_rows = []
                for f in fields:
                    table_rows.append({
                        "Field": f.get("field_name"),
                        "Extracted Value": f.get("field_value"),
                        "Type": f.get("field_type"),
                        "Confidence": f"{f.get('confidence', 1.0) * 100:.1f}%"
                    })
                st.dataframe(table_rows, use_container_width=True, height=400)
            else:
                st.info("No specific entity fields identified.")

            # Key-Value Pairs from document structure
            kv_pairs = structured_data.get("key_value_pairs", {})
            if kv_pairs:
                st.markdown("#### Detected Key-Value Associations")
                st.json(kv_pairs)

        with tab2:
            st.text_area("Raw Text Recognized by OCR", value=raw_text, height=420)

        with tab3:
            st.json(res)
            st.download_button(
                label="📥 Download JSON Result",
                data=json.dumps(res, indent=2),
                file_name=f"extraction_{file_name}.json",
                mime="application/json"
            )
