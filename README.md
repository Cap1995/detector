# Detector Heurístico de Posible Uso de IA en Textos (Streamlit)

App en Streamlit que calcula métricas lingüísticas (burstiness, TTR, repetición n-gram, etc.) y aplica criterios configurables para dar un puntaje 0–100.

## Ejecutar local
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
