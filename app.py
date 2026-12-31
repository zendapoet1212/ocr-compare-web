import time
import streamlit as st
from PIL import Image
from google import genai

st.set_page_config(page_title="Test AI OCR - Gemini API", layout="wide")
st.title("So sánh & Trích xuất Text gốc bằng AI OCR")

# Nhập API Key ở thanh bên trái (an toàn, không bị lộ trong code khi up GitHub)
with st.sidebar:
    st.header("Cấu hình API")
    api_key = st.text_input("Gemini API Key", type="password", placeholder="Dán key AIzaSy... vào đây")
    prompt = st.text_area(
        "Câu lệnh OCR (Prompt)",
        value="Hãy trích xuất toàn bộ chữ (OCR) có trong ảnh này. Giữ nguyên bố cục dòng, không tự ý tóm tắt hay giải thích thêm.",
        height=120,
    )

# Ô tải ảnh lên
uploaded_file = st.file_uploader("Tải ảnh cần quét lên (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    col_img, col_res = st.columns([1, 1.5])
    with col_img:
        st.subheader("Ảnh gốc")
        st.image(image, use_container_width=True)

    with col_res:
        st.subheader("Kết quả từ Gemini API")
        if st.button("Chạy OCR", type="primary"):
            if not api_key:
                st.error("Bạn chưa nhập Gemini API Key ở thanh bên trái!")
            else:
                with st.spinner("Đang gửi ảnh lên Gemini API..."):
                    try:
                        client = genai.Client(api_key=api_key)
                        start = time.time()
                        response = client.models.generate_content(
                            model="gemini-3.5-flash-lite",
                            contents=[image, prompt],
                        )
                        elapsed = time.time() - start

                        st.success(f"Hoàn tất trong {elapsed:.2f} giây")
                        st.text_area("Text gốc lọc được:", value=response.text or "", height=320)
                    except Exception as e:
                        st.error(f"Lỗi khi gọi Gemini API: {e}")