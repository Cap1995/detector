# app.py
from __future__ import annotations
import streamlit as st
import pandas as pd
from detector.engine import Criterion, DetectorConfig, score_text

st.set_page_config(page_title="Detector heurístico de IA", page_icon="🕵️", layout="wide")

st.title("🕵️ Detector heurístico de posible uso de IA en textos")
st.caption("⚠️ Ningún detector es infalible. Usa este puntaje como señal dentro de un proceso más amplio.")

with st.sidebar:
    st.header("⚙️ Configuración de criterios")
    default_criteria = [
        Criterion("burstiness", 15, 0.25, "below"),
        Criterion("rep_idx_2gram", 10, 0.10, "above"),
        Criterion("rep_idx_3gram", 10, 0.06, "above"),
        Criterion("avg_sentence_len", 10, 24, "above"),
        Criterion("punct_entropy", 10, 0.9, "below"),
        Criterion("ttr", 10, 0.38, "below"),
        Criterion("passive_rate", 5, 0.40, "above"),
    ]
    criteria_ui = []
    for i, c in enumerate(default_criteria):
        with st.expander(f"Criterio {i+1}: {c.key}"):
            direction = st.selectbox("Dirección", ["above", "below"],
                                     index=(0 if c.direction=="above" else 1), key=f"dir_{i}")
            threshold = st.number_input("Umbral", value=float(c.threshold), key=f"thr_{i}")
            weight = st.number_input("Peso", min_value=0.0, max_value=50.0,
                                     value=float(c.weight), step=1.0, key=f"w_{i}")
            criteria_ui.append(Criterion(c.key, weight, threshold, direction))

    cfg = DetectorConfig(criteria=criteria_ui)

st.subheader("✍️ Texto a evaluar")
texto = st.text_area("Texto", value="Pegue aquí el texto del estudiante...", height=200)

if st.button("Evaluar ahora", type="primary"):
    score, feats, triggers = score_text(texto, cfg)

    st.metric("Puntaje de sospecha (0-100)", f"{score:.1f}")
    st.progress(min(1.0, score/100.0))

    st.markdown("### 🔎 Reglas activadas")
    rules = pd.DataFrame([{
        "criterio": c.key,
        "umbral": c.threshold,
        "dirección": c.direction,
        "peso": c.weight,
        "valor medido": feats.get(c.key, float('nan')),
        "activado": "✅" if triggers.get(c.key, False) else "—"
    } for c in cfg.criteria])
    st.dataframe(rules, use_container_width=True)

    st.markdown("### 📊 Métricas lingüísticas")
    base = pd.DataFrame([feats]).T.reset_index()
    base.columns = ["métrica", "valor"]
    st.dataframe(base, use_container_width=True)
