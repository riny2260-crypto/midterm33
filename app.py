import streamlit as st
from supabase import create_client, Client
import pandas as pd
import easyocr
from PIL import Image
import numpy as np
import re
import fitz  # PyMuPDF

# 1. Supabase 접속 설정
url = st.secrets["supabase"]["url"]
key = st.secrets["supabase"]["key"]
supabase: Client = create_client(url, key)


# 2. AI 모델 로드 (캐시 처리하여 딱 한 번만 불러오기)
@st.cache_resource
def load_ocr_model():
    # gpu=False: 무료 서버에 그래픽카드가 없으므로 필수 설정
    return easyocr.Reader(['ko', 'en'], gpu=False)


# 3. 데이터베이스 명단 불러오기
def get_db_data():
    try:
        response = supabase.table("teacher_list").select("name, is_submitted").execute()
        df = pd.DataFrame(response.data)
        if not df.empty:
            df['is_submitted'] = df['is_submitted'].fillna(False)
        return df, None
    except Exception as e:
        return pd.DataFrame(), str(e)


# --- 웹 페이지 화면 구성 ---
st.set_page_config(page_title="이수증 제출 시스템", layout="wide")
st.title("🛡️ 이수증 자동 제출 시스템")

teacher_df, error_msg = get_db_data()

if not teacher_df.empty:
    # [현황판 섹션]
    st.subheader("📊 실시간 제출 현황")
    total = len(teacher_df)
    done = len(teacher_df[teacher_df['is_submitted'] == True])
    unsubmitted = teacher_df[teacher_df['is_submitted'] == False]['name'].tolist()

    c1, c2, c3 = st.columns(3)
    c1.metric("총 인원", f"{total}명")
    c2.metric("제출 완료", f"{done}명")
    c3.metric("제출률", f"{(done / total * 100):.1f}%" if total > 0 else "0%")

    if unsubmitted:
        st.error(f"❌ 미제출자: {', '.join(unsubmitted)}")
    else:
        st.success("🎉 모든 선생님이 제출하셨습니다!")

    st.divider()

    # [파일 업로드 섹션]
    st.subheader("📸 이수증 업로드")
    uploaded_files = st.file_uploader("파일(PDF, JPG, PNG)을 올려주세요", type=['pdf', 'jpg', 'png'],
                                      accept_multiple_files=True)

    if uploaded_files:
        # 모델을 여기서 로드해야 초기 "Oh no"를 방지할 수 있습니다.
        with st.spinner("AI 분석 엔진을 가동 중입니다... (잠시만 기다려주세요)"):
            reader = load_ocr_model()

        logs = []
        for uploaded_file in uploaded_files:
            try:
                # PDF -> 이미지 변환 (화질 최적화)
                if uploaded_file.type == "application/pdf":
                    pdf_bytes = uploaded_file.read()
                    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                    page = doc.load_page(0)
                    pix = page.get_pixmap(matrix=fitz.Matrix(2.2, 2.2))
                    image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                else:
                    image = Image.open(uploaded_file)

                # AI로 텍스트와 위치 읽기
                image_np = np.array(image)
                ocr_results = reader.readtext(image_np, detail=1)

                detected_name = "미확인"
                all_texts = [res[1] for res in ocr_results]

                # --- 1단계: '성명' 레이블 위치 찾기 ---
                label_box = None
                for (bbox, text, prob) in ocr_results:
                    clean_t = re.sub(r'[^가-힣]', '', text)
                    if any(k in clean_t for k in ['성명', '이름']):
                        label_box = bbox
                        break

                # --- 2단계: 레이블 옆의 글자를 이름으로 추정 ---
                if label_box:
                    label_y_mid = (label_box[0][1] + label_box[2][1]) / 2
                    label_x_right = label_box[1][0]
                    for (bbox, text, prob) in ocr_results:
                        t_clean = re.sub(r'[^가-힣]', '', text)
                        if 2 <= len(t_clean) <= 4 and t_clean not in ['성명', '이름']:
                            t_y_mid = (bbox[0][1] + bbox[2][1]) / 2
                            # 높이가 비슷하고 성명 글자보다 오른쪽에 있는 경우
                            if abs(label_y_mid - t_y_mid) < 50 and bbox[0][0] >= label_x_right - 20:
                                # 명단과 대조 (3글자 중 2글자 맞으면 오타로 인정)
                                for real_name in teacher_df['name'].values:
                                    if sum(1 for a, b in zip(t_clean[:3], real_name[:3]) if a == b) >= 2:
                                        detected_name = real_name
                                        break
                            if detected_name != "미확인": break

                # --- 3단계: 위치로 못 찾으면 전체 텍스트에서 검색 ---
                if detected_name == "미확인":
                    for real_name in teacher_df['name'].values:
                        for raw_text in all_texts:
                            clean_raw = re.sub(r'[^가-힣]', '', raw_text)
                            if real_name in clean_raw or (len(clean_raw) >= 2 and sum(
                                    1 for a, b in zip(clean_raw[:3], real_name[:3]) if a == b) >= 2):
                                detected_name = real_name
                                break
                        if detected_name != "미확인": break

                # 결과 업데이트
                if detected_name != "미확인":
                    supabase.table("teacher_list").update({"is_submitted": True}).eq("name", detected_name).execute()
                    status = f"✅ {detected_name} 선생님 확인"
                else:
                    status = "❓ 인식 실패"
                    with st.expander(f"🔍 '{uploaded_file.name}' 분석 실패 원인"):
                        st.write(f"추출된 전체 텍스트: {', '.join(all_texts)}")

                logs.append({"파일명": uploaded_file.name, "인식 성명": detected_name, "결과": status})

            except Exception as e:
                st.error(f"파일 처리 중 오류: {e}")

        if logs:
            st.table(pd.DataFrame(logs))
            if st.button("현황판 새로고침"):
                st.rerun()