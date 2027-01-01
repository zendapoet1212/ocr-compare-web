import io
import re
import time
from collections import Counter
import numpy as np
import requests
import streamlit as st
from PIL import Image
from google import genai
import easyocr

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

@st.cache_resource(show_spinner="Đang tải model EasyOCR (chỉ mất ~10-15 giây ở lần đầu)...")
def load_easyocr(lang_list: tuple):
    return easyocr.Reader(list(lang_list), gpu=False)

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
    # Engine 1 hỗ trợ mã 'vie', Engine 2 hỗ trợ tốt chữ in trên bao bì với 'eng/auto'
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

def run_easyocr(image: Image.Image, lang_choice: str):
    lang_tuple = ("vi", "en") if lang_choice == "vi+en" else (lang_choice,)
    reader = load_easyocr(lang_tuple)
    img_array = np.array(image.convert("RGB"))
    start = time.time()
    # detail=0 để chỉ lấy danh sách các dòng chữ theo thứ tự
    lines = reader.readtext(img_array, detail=0, paragraph=False)
    elapsed = time.time() - start
    text = "\n".join(str(line) for line in lines).strip()
    return text, elapsed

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
    ocrspace_lang = st.selectbox("Ngôn ngữ OCR.space", ["vie", "eng", "auto"], index=1)
    st.caption("Mặc định 'eng' (Engine 2) đọc bao bì thuốc tốt nhất; 'vie' dùng Engine 1.")

    st.divider()
    st.header("3. EasyOCR")
    easy_lang = st.selectbox(
        "Ngôn ngữ EasyOCR",
        options=["vi+en", "vi", "en"],
        index=0,
        help="'vi+en' nhận diện tốt cả tiếng Việt lẫn tiếng Anh trên nhãn thuốc.",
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

        # Cột 3: EasyOCR
        with col3:
            st.subheader("3. EasyOCR")
            with st.spinner("Đang chạy EasyOCR..."):
                try:
                    text, elapsed = run_easyocr(image, easy_lang)
                    st.success(f"Hoàn tất: {elapsed:.2f} giây | {len(text)} ký tự")
                    st.text_area("Text gốc (EasyOCR)", value=text, height=280, key="out_easyocr")
                    kws = extract_keywords(text)
                    st.caption("Keyword gợi ý: " + (", ".join(f"{w} ({c})" for w, c in kws) if kws else "Không có"))
                    results["EasyOCR"] = {"Thời gian": f"{elapsed:.2f}s", "Số ký tự": len(text), "Số từ": len(text.split())}
                except Exception as e:
                    st.error(f"Lỗi EasyOCR: {e}")

        if results:
            st.divider()
            st.subheader("Bảng so sánh nhanh")
            md = "| AI OCR | Thời gian | Số ký tự | Số từ |\n| :--- | :---: | :---: | :---: |\n"
            for name, info in results.items():
                md += f"| {name} | {info['Thời gian']} | {info['Số ký tự']} | {info['Số từ']} |\n"
            st.markdown(md)