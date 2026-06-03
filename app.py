import streamlit as st
import pandas as pd
import numpy as np
import time
import joblib
import json
from datetime import datetime

st.set_page_config(
    page_title="СППВР: Тромбоэмболия легочной артерии",
    page_icon=":material/genetics:", 
    layout="centered",
    initial_sidebar_state="expanded"
)

def apply_custom_css():
    st.markdown("""
        <style>
        .stApp { background-color: #F8F9FA; color: #212529; font-family: 'Inter', -apple-system, sans-serif; }
        section[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E9ECEF; width: 300px !important; }
        .stButton > button { width: 100%; border-radius: 4px; text-align: left; padding: 0.6rem 1rem; margin-bottom: 0.5rem; border: 1px solid #DEE2E6; background-color: #FFFFFF; color: #495057; transition: all 0.2s; }
        .stButton > button:hover { border-color: #0D6EFD; color: #0D6EFD; background-color: #F8F9FA; }
        .result-container { background-color: #FFFFFF; padding: 2rem; border-radius: 8px; border: 1px solid #E9ECEF; margin-top: 1.5rem; margin-bottom: 1.5rem; }
        .feature-row { display: flex; justify-content: space-between; padding: 0.5rem 0; border-bottom: 1px solid #F1F3F5; }
        .alert-dark { background-color: #343A40; color: #F8F9FA; padding: 1rem; border-radius: 4px; margin-bottom: 1rem; border: 1px solid #212529; font-size: 0.95rem; }
        </style>
    """, unsafe_allow_html=True)

CLINICAL_LABELS = {
    'HeartRate': 'Частота сердечных сокращений',
    'RespRate': 'Частота дыхательных движений',
    'SpO2': 'Сатурация (SpO2)',
    'SysBP': 'Систолическое АД',
    'TempC': 'Температура тела',
    'Lactate': 'Уровень лактата',
    'Lactate_measured': 'Факт измерения лактата',
    'Troponin_measured': 'Факт исследования тропонина',
    'admission_type_URGENT': 'Неотложный тип госпитализации',
    'admission_type_EMERGENCY': 'Экстренный тип госпитализации'
}

@st.cache_resource
def load_assets():
    try:
        model = joblib.load('pe_logistic_model.pkl')
        scaler = joblib.load('pe_scaler.pkl')
        return model, scaler
    except Exception as e:
        st.markdown(f'<div class="alert-dark">Ошибка при загрузке файлов модели: {e}</div>', unsafe_allow_html=True)
        st.stop()

def run_prediction(data, model, scaler):
    features = pd.DataFrame([data])
    numeric_cols = ['HeartRate', 'RespRate', 'SpO2', 'SysBP', 'TempC', 'Lactate']
    
    features[numeric_cols] = scaler.transform(features[numeric_cols])
    features = features[model.feature_names_in_]
    
    prob = model.predict_proba(features)[0][1]
    prediction = model.predict(features)[0]
    
    impacts = []
    for name, coef in zip(model.feature_names_in_, model.coef_[0]):
        val = features[name].iloc[0]
        contribution = coef * val 
        impacts.append({
            'label': CLINICAL_LABELS.get(name, name),
            'contribution': contribution,
            'abs_contribution': abs(contribution)
        })
    
    impacts = sorted(impacts, key=lambda x: x['abs_contribution'], reverse=True)[:5]
    return prediction, prob, impacts

def render_about():
    st.header("О системе")
    st.write("Данная предиктивная система разработана для стратификации пациентов по группам риска развития тромбоэмболии легочной артерии (ТЭЛА).")
    st.markdown('<div class="alert-dark">Система предназначена исключительно для использования квалифицированным медицинским персоналом.</div>', unsafe_allow_html=True)

def render_assessment():
    st.header("Оценка риска ТЭЛА")
    model, scaler = load_assets()
    
    col1, col2 = st.columns(2)
    
    with col1:
        hr = st.number_input("ЧСС (уд/мин)", min_value=30, max_value=250, value=80, step=1, key="hr")
        sbp = st.number_input("Систолическое АД (мм рт.ст.)", min_value=40, max_value=250, value=120, step=1, key="sbp")
        temp = st.number_input("Температура тела (°C)", min_value=30.0, max_value=45.0, value=36.6, step=0.1, format="%.2f", key="temp")
        
    with col2:
        rr = st.number_input("ЧДД (в мин)", min_value=4, max_value=60, value=18, step=1, key="rr")
        spo2 = st.number_input("Сатурация (SpO2, %)", min_value=50, max_value=100, value=97, step=1, key="spo2")
        adm_type = st.selectbox("Тип госпитализации", ["Экстренная", "Неотложная", "Плановая"], key="adm_type")

    st.markdown("---")
    
    c3, c4 = st.columns(2)
    with c3:
        lac_m = st.checkbox("Лактат измерен", key="lac_m")
        if lac_m:
            lac_v = st.number_input("Уровень лактата (ммоль/л)", min_value=0.0, max_value=30.0, value=2.0, step=0.1, key="lac_v")
        else:
            lac_v = 0.0
            
    with c4:
        trop_m = st.checkbox("Тропонин исследован", key="trop_m")

    st.markdown("<br>", unsafe_allow_html=True)
    
    disclaimer = st.checkbox("Я подтверждаю, что являюсь медицинским работником, и понимаю, что результаты носят рекомендательный характер.", key="disclaimer")
    
    if st.button("Выполнить анализ", type="primary"):
        if not disclaimer:
            st.markdown('<div class="alert-dark">Для выполнения анализа необходимо подтвердить статус медицинского работника.</div>', unsafe_allow_html=True)
        else:
            st.session_state.analyzed = True

    if st.session_state.get('analyzed', False) and disclaimer:
        warnings = []
        if hr < 45 or hr > 150: warnings.append(f"ЧСС ({hr} уд/мин)")
        if spo2 < 85: warnings.append(f"SpO2 ({spo2}%)")
        if sbp < 70 or sbp > 200: warnings.append(f"САД ({sbp} мм рт.ст.)")
        if temp < 35.0 or temp > 39.5: warnings.append(f"T тела ({temp:.1f} °C)")
        if lac_m and lac_v > 10.0: warnings.append(f"Лактат ({lac_v} ммоль/л)")

        if warnings:
            st.markdown(f'<div class="alert-dark"><b>Внимание! Введены экстремальные значения:</b> {", ".join(warnings)}. Убедитесь, что это не опечатка.</div>', unsafe_allow_html=True)

        input_data = {
            'HeartRate': hr, 'RespRate': rr, 'SpO2': spo2, 'SysBP': sbp, 'TempC': temp,
            'Lactate': lac_v if lac_m else 0, 'Lactate_measured': 1 if lac_m else 0,
            'Troponin_measured': 1 if trop_m else 0,
            'admission_type_URGENT': 1 if adm_type == "Неотложная" else 0,
            'admission_type_EMERGENCY': 1 if adm_type == "Экстренная" else 0
        }
        
        pred, prob, impacts = run_prediction(input_data, model, scaler)
        
        risk_color = "#DC3545" if pred == 1 else "#198754"
        risk_label = "ВЫСОКИЙ" if pred == 1 else "НИЗКИЙ"
        
        st.markdown(f"""
            <div class="result-container">
                <p style="margin:0; color:#6C757D; font-size:0.9rem;">Группа риска пациента</p>
                <h2 style="color:{risk_color}; margin:0.5rem 0;">{risk_label} РИСК</h2>
                <p style="font-size:1.1rem;">Вероятность: <b>{prob*100:.1f}%</b></p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### Клиническое обоснование")
        for item in impacts:
            direction = "↑" if item['contribution'] > 0 else "↓"
            d_color = "#DC3545" if item['contribution'] > 0 else "#198754"
            st.markdown(f"""
                <div class="feature-row">
                    <span>{item['label']}</span>
                    <span style="color:{d_color}; font-weight:bold;">{direction}</span>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("### Экспорт в МИС")
        
        export_data = {
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "patient_data": {
                "heart_rate": hr,
                "respiratory_rate": rr,
                "spo2": spo2,
                "systolic_bp": sbp,
                "temperature": temp,
                "lactate_measured": lac_m,
                "lactate_value": lac_v if lac_m else None,
                "troponin_measured": trop_m,
                "admission_type": adm_type
            },
            "assessment_results": {
                "risk_group": risk_label,
                "probability_percent": round(prob * 100, 1),
                "key_factors": [
                    {
                        "factor": item['label'], 
                        "impact": "increases risk" if item['contribution'] > 0 else "decreases risk",
                        "contribution_value": round(item['contribution'], 3)
                    } for item in impacts
                ]
            }
        }
        
        json_str = json.dumps(export_data, ensure_ascii=False, indent=2)
        
        st.download_button(
            label="Скачать результаты (JSON)",
            data=json_str,
            file_name=f"tela_assessment_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
            mime="application/json"
        )

    st.markdown("<br>", unsafe_allow_html=True)
    
    if st.button("Сбросить данные"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

def main():
    apply_custom_css()
    if 'page' not in st.session_state:
        st.session_state.page = 'assessment'
    
    with st.sidebar:
        st.markdown("<h2 style='margin-bottom:1.5rem;'>Навигация</h2>", unsafe_allow_html=True)
        if st.button("Оценка риска ТЭЛА"): st.session_state.page = 'assessment'
        if st.button("О системе"): st.session_state.page = 'about'

    if st.session_state.page == 'assessment':
        render_assessment()
    else:
        render_about()

if __name__ == "__main__":
    main()