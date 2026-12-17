# DIA-SCAN — Clasificación de Enfermos Diabéticos (TFM CEMP - MIA)

Sistema de Machine Learning y explicabilidad clínica (XAI) para el Proyecto 2 del TFM del Máster en Inteligencia Artificial (CEMP) sobre el dataset Pima Indians Diabetes.

## Archivos incluidos
- `tfm_diabetes.py`: Auditoría clínica, pipeline anti-leakage (KNNImputer + StandardScaler + SMOTE), validación cruzada 10-Fold, generación de gráficas (300 DPI + SHAP) e inferencia con control de duplicados.
- `ui_retro_diabetes.py`: Interfaz interactiva de terminal clínica (DIA-SCAN).
- `DIA-SCAN.bat`: Lanzador rápido para Windows.
- `diabetes.csv`: Dataset base (UCI).
- `resultados_tfm/`: Figuras y tablas exportadas.
- `requirements.txt`: Dependencias de Python.

## Ejecución en Windows (CMD)
```cmd
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
chcp 65001
python ui_retro_diabetes.py
