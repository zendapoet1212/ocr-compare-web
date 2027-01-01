import os
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
import io
import re
import time
from collections import Counter
import numpy as np
import requests
import streamlit as st
from PIL import Image
from google import genai
from paddleocr import PaddleOCR

st.set_page_config(page_title="So sánh 3 AI OCR", layout="wide")
st.title("So sánh 3 AI OCR & Trích xuất Keyword")

STOPWORDS = {
    "và", "của", "các", "có", "được", "trong", "cho", "là", "những", "với",
    "một", "này", "để", "không", "như", "khi", "về", "từ", "đã", "sẽ", "cũng",
    "nhiều", "người", "thể", "trên", "dưới", "theo", "tại", "bị", "vào", "ra",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
}

def extract_keywords(text: str, top_n: int = 10):
    if not text or not text.strip():
        return []
    words = re.findall(r"[A-Za-zÀ-ỹ0-9]{3,}", text.lower())
    filtered = [w for w in words if w not in STOPWORDS and not w.isdigit()]
    return Counter(filtered).most_common(top_n)

@st.cache_resource(show_spinner="Đang tải model PaddleOCR (chỉ mất vài giây ở lần đầu)...")
def load_paddle_ocr(lang: str):
    return PaddleOCR(use_angle_cls=True, lang=lang, enable_mkldnn=False)

def run_gemini_ocr(image: Image.Image, api_key: str, prompt: str):
    start = time.time()
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[image, prompt],
    )
    elapsed = time.time() - start
    return (response.text or "").strip(), elapsed

def run_ocrspace(uploaded_bytes: bytes, filename: str, api_key: str, lang: str):
    start = time.time()
    engine = 1 if lang == "vie" else 2
    resp = requests.post(
        "https://api.ocr.space/parse/image",
        files={"file": (filename, io.BytesIO(uploaded_bytes))},
        data={
            "apikey": api_key,
            "language": lang,
            "OCREngine": engine,
            "isOverlayRequired": False,
        },
        timeout=60,
    )
    elapsed = time.time() - start
    data = resp.json()
    if data.get("IsErroredOnProcessing"):
        err = data.get("ErrorMessage") or "Lỗi không xác định từ OCR.space"
        raise RuntimeError(str(err))
    parsed = data.get("ParsedResults", [])
    text = "\n".join(item.get("ParsedText", "") for item in parsed).strip()
    return text, elapsed

def run_paddle_ocr(image: Image.Image, lang: str):
    ocr = load_paddle_ocr(lang)
    img_array = np.array(image.convert("RGB"))
    start = time.time()
    result = ocr.ocr(img_array)
    elapsed = time.time() - start

    lines = []
    if result:
        first = result[0]
        # Định dạng PaddleOCR 3.x (trả về dict/object có 'rec_texts')
        if isinstance(first, dict) and "rec_texts" in first:
            lines = [str(t) for t in first["rec_texts"]]
        elif hasattr(first, "get") and first.get("rec_texts") is not None:
            lines = [str(t) for t in first.get("rec_texts")]
        # Định dạng PaddleOCR 2.x (list lồng nhau)
        elif isinstance(first, list):
            for line in first:
                if len(line) >= 2 and line[1]:
                    lines.append(line[1][0])
    return "\n".join(lines).strip(), elapsed

# Sidebar cấu hình
with st.sidebar:
    st.header("1. Gemini API")
    gemini_key = st.text_input("Gemini API Key", type="password", placeholder="Dán key AQ... vào đây")
    gemini_prompt = st.text_area(
        "Prompt cho Gemini",
        value="Hãy trích xuất toàn bộ chữ (OCR) có trong ảnh này. Giữ nguyên bố cục dòng, không tự ý tóm tắt hay giải thích thêm.",
        height=90,
    )

    st.divider()
    st.header("2. OCR.space API")
    ocrspace_key = st.text_input(
        "OCR.space API Key",
        value="helloworld",
        help="Dùng 'helloworld' để test hoặc đăng ký key free riêng tại ocr.space/ocrapi",
    )
    ocrspace_lang = st.selectbox("Ngôn ngữ OCR.space", ["vie", "eng", "auto"], index=0)
    st.caption("Tự động dùng Engine 1 cho 'vie' và Engine 2 cho 'eng/auto'.")

    st.divider()
    st.header("3. PaddleOCR")
    paddle_lang = st.selectbox(
        "Ngôn ngữ PaddleOCR",
        options=["vi", "en"],
        index=0,
        help="'vi' hỗ trợ cả tiếng Việt lẫn tiếng Anh (Latinh).",
    )

uploaded_file = st.file_uploader("Tải ảnh cần quét lên (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    uploaded_bytes = uploaded_file.getvalue()
    image = Image.open(io.BytesIO(uploaded_bytes))
    st.image(image, caption="Ảnh gốc đã tải lên", width=360)

    if st.button("Chạy cả 3 AI OCR & So sánh", type="primary"):
        col1, col2, col3 = st.columns(3)
        results = {}

        # Cột 1: Gemini API
        with col1:
            st.subheader("1. Gemini API")
            if not gemini_key:
                st.warning("Chưa nhập Gemini API Key ở thanh bên trái.")
            else:
                with st.spinner("Đang gọi Gemini..."):
                    try:
                        text, elapsed = run_gemini_ocr(image, gemini_key, gemini_prompt)
                        st.success(f"Hoàn tất: {elapsed:.2f} giây | {len(text)} ký tự")
                        st.text_area("Text gốc (Gemini)", value=text, height=280, key="out_gemini")
                        kws = extract_keywords(text)
                        st.caption("Keyword gợi ý: " + (", ".join(f"{w} ({c})" for w, c in kws) if kws else "Không có"))
                        results["Gemini API"] = {"Thời gian": f"{elapsed:.2f}s", "Số ký tự": len(text), "Số từ": len(text.split())}
                    except Exception as e:
                        st.error(f"Lỗi Gemini: {e}")

        # Cột 2: OCR.space API
        with col2:
            st.subheader("2. OCR.space API")
            with st.spinner("Đang gọi OCR.space..."):
                try:
                    text, elapsed = run_ocrspace(uploaded_bytes, uploaded_file.name, ocrspace_key, ocrspace_lang)
                    st.success(f"Hoàn tất: {elapsed:.2f} giây | {len(text)} ký tự")
                    st.text_area("Text gốc (OCR.space)", value=text, height=280, key="out_ocrspace")
                    kws = extract_keywords(text)
                    st.caption("Keyword gợi ý: " + (", ".join(f"{w} ({c})" for w, c in kws) if kws else "Không có"))
                    results["OCR.space API"] = {"Thời gian": f"{elapsed:.2f}s", "Số ký tự": len(text), "Số từ": len(text.split())}
                except Exception as e:
                    st.error(f"Lỗi OCR.space: {e}")

        # Cột 3: PaddleOCR
        with col3:
            st.subheader("3. PaddleOCR")
            with st.spinner("Đang chạy PaddleOCR..."):
                try:
                    text, elapsed = run_paddle_ocr(image, paddle_lang)
                    st.success(f"Hoàn tất: {elapsed:.2f} giây | {len(text)} ký tự")
                    st.text_area("Text gốc (PaddleOCR)", value=text, height=280, key="out_paddle")
                    kws = extract_keywords(text)
                    st.caption("Keyword gợi ý: " + (", ".join(f"{w} ({c})" for w, c in kws) if kws else "Không có"))
                    results["PaddleOCR"] = {"Thời gian": f"{elapsed:.2f}s", "Số ký tự": len(text), "Số từ": len(text.split())}
                except Exception as e:
                    st.error(f"Lỗi PaddleOCR: {e}")

        if results:
            st.divider()
            st.subheader("Bảng so sánh nhanh")
            rows = [{"AI OCR": name, **info} for name, info in results.items()]
            st.table(rows)