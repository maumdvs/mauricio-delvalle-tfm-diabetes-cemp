"""
================================================================================
TFM - MÁSTER EN INTELIGENCIA ARTIFICIAL (CEMP)
Proyecto 2: Clasificación de Enfermos Diabéticos (Pima Indians Diabetes Dataset)
================================================================================
Ciclo metodológico completo alineado con las fases CEMP / CRISP-DM y TRIPOD+AI:
  1. Carga y auditoría clínica de datos (Tabla 1: detección de ceros implícitos).
  2. EDA y Figura 1: Mapa de calor de correlaciones tras imputación.
  3. División estratificada (80/20) sin fuga de datos (data leakage).
  4. Pipelines anti-leakage (KNNImputer + StandardScaler + SMOTE) y validación
     cruzada estratificada de 10 pliegues comparando:
     - Regresión Logística (LR)
     - Random Forest (RF)
     - XGBoost (XGB)
     - Support Vector Machine (SVM)
     - Red Neuronal Artificial (MLP)
  5. Generación de Tabla 3 (Accuracy, Precisión, Sensibilidad, Especificidad,
     F1-Score y AUC-ROC) y selección automática del modelo ganador.
  6. Gráficas para memoria y defensa (300 DPI):
     - Figura 1: Heatmap de correlaciones
     - Figura 2: Curvas ROC comparativas
     - Figura 3: Matriz de confusión del modelo ganador
     - Figura 4: Explicabilidad XAI con gráfico SHAP Beeswarm
  7. Inferencia escalable para nuevos pacientes con control de duplicados.
================================================================================
"""

import os
import warnings
from typing import Dict, List, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    make_scorer,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ==============================================================================
# CONFIGURACIÓN GLOBAL Y CONSTANTES CLÍNICAS
# ==============================================================================
RUTA_DATASET_BASE = "diabetes.csv"
RUTA_NUEVOS_PACIENTES = "nuevos_pacientes_diabetes.csv"
DIR_RESULTADOS = "resultados_tfm"
RANDOM_STATE = 42

COLUMNAS_FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
COLUMNA_TARGET = "Outcome"

# Variables fisiológicamente incompatibles con el valor 0 (Pregnancies sí admite 0)
COLUMNAS_CERO_INVALIDO = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

# Referencia global al modelo ganador entrenado para inferencia directa
MODELO_GANADOR_GLOBAL: ImbPipeline = None
NOMBRE_MODELO_GANADOR: str = ""


# ==============================================================================
# 1. CARGA, AUDITORÍA CLÍNICA (TABLA 1) Y LIMPIEZA DE DATOS
# ==============================================================================
def cargar_datos(ruta_csv: str = RUTA_DATASET_BASE) -> pd.DataFrame:
    """Carga el conjunto de datos base diabetes.csv."""
    if not os.path.exists(ruta_csv):
        raise FileNotFoundError(
            f"No se encontró el archivo '{ruta_csv}'. "
            "Colócalo en el mismo directorio que este script."
        )
    return pd.read_csv(ruta_csv)


def auditar_calidad_datos(df: pd.DataFrame) -> pd.DataFrame:
    """
    Genera e imprime la Tabla 1 del TFM: auditoría de distribución de clases
    y porcentaje de ceros codificados como valores faltantes.
    """
    total = len(df)
    conteo_clases = df[COLUMNA_TARGET].value_counts()
    neg = conteo_clases.get(0, 0)
    pos = conteo_clases.get(1, 0)

    print("=" * 75)
    print("AUDITORÍA DEL DATASET (TABLA 1 - CEMP)")
    print("=" * 75)
    print(f"Total de registros (N): {total}")
    print(f"Casos Negativos (0)   : {neg} ({neg / total * 100:.2f}%)")
    print(f"Casos Positivos (1)   : {pos} ({pos / total * 100:.2f}%)\n")

    filas = []
    for col in COLUMNAS_FEATURES:
        n_ceros = int((df[col] == 0).sum())
        es_invalido = col in COLUMNAS_CERO_INVALIDO
        pct_faltante = (n_ceros / total * 100) if es_invalido else 0.0
        tratamiento = "Imputación KNN (0 -> NaN)" if es_invalido else "Válido (sin imputar)"
        filas.append(
            {
                "Variable": col,
                "Valores_Cero_n": n_ceros,
                "Pct_Faltantes_Real": round(pct_faltante, 2),
                "Tratamiento": tratamiento,
            }
        )

    tabla_auditoria = pd.DataFrame(filas)
    print(tabla_auditoria.to_string(index=False))
    print("=" * 75 + "\n")

    os.makedirs(DIR_RESULTADOS, exist_ok=True)
    tabla_auditoria.to_csv(os.path.join(DIR_RESULTADOS, "tabla_1_auditoria.csv"), index=False)
    return tabla_auditoria


def transformar_ceros_a_nan(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convierte valores 0 fisiológicamente imposibles a NaN.
    Transformación determinista por fila (sin fuga de datos).
    """
    df_limpio = df.copy()
    for col in COLUMNAS_CERO_INVALIDO:
        if col in df_limpio.columns:
            df_limpio[col] = df_limpio[col].replace(0, np.nan)
    return df_limpio


# ==============================================================================
# 2. ANÁLISIS EXPLORATORIO: FIGURA 1 (HEATMAP DE CORRELACIONES)
# ==============================================================================
def generar_figura_1_correlaciones(X_train: pd.DataFrame, y_train: pd.Series) -> None:
    """
    Genera la Figura 1 (Heatmap de correlaciones tras imputación KNN sobre train).
    Se ajusta únicamente sobre X_train para mantener rigor anti-leakage.
    """
    imputador = KNNImputer(n_neighbors=5, weights="distance")
    X_imputado = pd.DataFrame(
        imputador.fit_transform(X_train), columns=COLUMNAS_FEATURES, index=X_train.index
    )
    df_corr = X_imputado.copy()
    df_corr[COLUMNA_TARGET] = y_train.values

    plt.figure(figsize=(10, 8))
    matriz_corr = df_corr.corr()
    mascara = np.triu(np.ones_like(matriz_corr, dtype=bool))
    sns.heatmap(
        matriz_corr,
        mask=mascara,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
    )
    plt.title("Figura 1. Mapa de calor de correlaciones tras imputación KNN", fontsize=13, pad=12)
    plt.tight_layout()
    ruta = os.path.join(DIR_RESULTADOS, "figura_1_correlaciones.png")
    plt.savefig(ruta, dpi=300)
    plt.close()
    print(f"[GRÁFICA GUARDADA] {ruta}")


# ==============================================================================
# 3. CONSTRUCCIÓN DE PIPELINES Y VALIDACIÓN CRUZADA ESTRATIFICADA (10-FOLD)
# ==============================================================================
def definir_modelos() -> Dict[str, object]:
    """Define los 5 clasificadores supervisados descritos en el Marco Teórico y Tabla 2."""
    return {
        "Regresión Logística": LogisticRegression(
            max_iter=1000, C=1.0, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=4, random_state=RANDOM_STATE
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        ),
        "SVM (RBF)": SVC(
            C=1.0, kernel="rbf", probability=True, random_state=RANDOM_STATE
        ),
        "Red Neuronal (MLP)": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=RANDOM_STATE,
        ),
    }


def crear_pipeline(modelo: object) -> ImbPipeline:
    """
    Construye un Pipeline secuencial libre de data leakage:
      1. KNNImputer (imputación multivariada)
      2. StandardScaler (normalización Z-score)
      3. SMOTE (balanceo sintético solo en entrenamiento)
      4. Clasificador supervisado
    """
    return ImbPipeline(
        steps=[
            ("imputador_knn", KNNImputer(n_neighbors=5, weights="distance")),
            ("escalador", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clasificador", modelo),
        ]
    )


def entrenar_y_evaluar_modelos(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, ImbPipeline], str]:
    """
    Ejecuta validación cruzada estratificada de 10 pliegues para generar la Tabla 3,
    entrena cada pipeline sobre X_train y selecciona el modelo ganador por AUC-ROC.
    """
    modelos = definir_modelos()
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

    # Métricas clínicas exactas exigidas en el TFM
    metricas = {
        "accuracy": "accuracy",
        "precision": "precision",
        "sensibilidad": "recall",
        "especificidad": make_scorer(recall_score, pos_label=0),
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    resultados_tabla_3 = []
    pipelines_entrenados: Dict[str, ImbPipeline] = {}

    print("=" * 85)
    print("EJECUTANDO VALIDACIÓN CRUZADA ESTRATIFICADA (10 PLIEGUES) - TABLA 3")
    print("=" * 85)

    for nombre, clasificador in modelos.items():
        pipe = crear_pipeline(clasificador)
        cv_res = cross_validate(
            pipe, X_train, y_train, cv=skf, scoring=metricas, n_jobs=-1
        )

        # Ajustar el pipeline definitivo sobre todo X_train para evaluación en test e inferencia
        pipe.fit(X_train, y_train)
        pipelines_entrenados[nombre] = pipe

        resultados_tabla_3.append(
            {
                "Modelo": nombre,
                "Accuracy (%)": round(cv_res["test_accuracy"].mean() * 100, 2),
                "Precisión (%)": round(cv_res["test_precision"].mean() * 100, 2),
                "Sensibilidad / Recall (%)": round(cv_res["test_sensibilidad"].mean() * 100, 2),
                "Especificidad (%)": round(cv_res["test_especificidad"].mean() * 100, 2),
                "F1-Score (%)": round(cv_res["test_f1"].mean() * 100, 2),
                "AUC-ROC": round(cv_res["test_roc_auc"].mean(), 4),
            }
        )

    df_tabla_3 = pd.DataFrame(resultados_tabla_3).sort_values(
        by=["AUC-ROC", "F1-Score (%)"], ascending=False
    ).reset_index(drop=True)

    print(df_tabla_3.to_string(index=False))
    print("=" * 85 + "\n")

    ruta_csv = os.path.join(DIR_RESULTADOS, "tabla_3_resultados_cv10.csv")
    df_tabla_3.to_csv(ruta_csv, index=False)
    print(f"[TABLA GUARDADA] {ruta_csv}")

    nombre_ganador = str(df_tabla_3.loc[0, "Modelo"])
    modelo_ganador = pipelines_entrenados[nombre_ganador]

    # Reporte clínico detallado del modelo ganador sobre el conjunto de prueba (20%)
    y_pred_test = modelo_ganador.predict(X_test)
    print("\n" + "=" * 75)
    print(f"EVALUACIÓN FINAL EN CONJUNTO DE PRUEBA (20%) - GANADOR: {nombre_ganador}")
    print("=" * 75)
    print(
        classification_report(
            y_test,
            y_pred_test,
            target_names=["Negativo (0)", "Positivo / Diabetes (1)"],
            digits=4,
        )
    )
    print("=" * 75 + "\n")

    return df_tabla_3, pipelines_entrenados, nombre_ganador


# ==============================================================================
# 4. GRÁFICAS OBLIGATORIAS DEL TFM (FIGURAS 2, 3 Y 4 - XAI SHAP)
# ==============================================================================
def generar_figura_2_curvas_roc(
    pipelines: Dict[str, ImbPipeline], X_test: pd.DataFrame, y_test: pd.Series
) -> None:
    """Genera la Figura 2: Curvas ROC comparativas sobre el conjunto de prueba."""
    plt.figure(figsize=(9, 7))
    for nombre, pipe in pipelines.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f"{nombre} (AUC = {roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Azar (AUC = 0.500)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Tasa de Falsos Positivos (1 - Especificidad)", fontsize=11)
    plt.ylabel("Tasa de Verdaderos Positivos (Sensibilidad)", fontsize=11)
    plt.title("Figura 2. Curvas ROC comparativas de los modelos de clasificación", fontsize=13)
    plt.legend(loc="lower right", frameon=True)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    ruta = os.path.join(DIR_RESULTADOS, "figura_2_curvas_roc.png")
    plt.savefig(ruta, dpi=300)
    plt.close()
    print(f"[GRÁFICA GUARDADA] {ruta}")


def generar_figura_3_matriz_confusion(
    modelo_ganador: ImbPipeline,
    nombre_ganador: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Genera la Figura 3: Matriz de confusión del modelo ganador."""
    y_pred = modelo_ganador.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Negativo (0)", "Positivo (1)"],
        yticklabels=["Negativo (0)", "Positivo (1)"],
        annot_kws={"size": 14},
    )
    plt.xlabel("Predicción del Modelo", fontsize=11)
    plt.ylabel("Diagnóstico Real", fontsize=11)
    plt.title(f"Figura 3. Matriz de Confusión - {nombre_ganador}", fontsize=13, pad=12)
    plt.tight_layout()

    ruta = os.path.join(DIR_RESULTADOS, "figura_3_matriz_confusion.png")
    plt.savefig(ruta, dpi=300)
    plt.close()
    print(f"[GRÁFICA GUARDADA] {ruta}")


def generar_figura_4_shap(
    modelo_ganador: ImbPipeline,
    nombre_ganador: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> None:
    """
    Genera la Figura 4: Gráfico de resumen SHAP (Beeswarm plot) para explicar
    la contribución clínica de cada biomarcador en el modelo ganador.
    """
    # Transformar X_train y X_test con las etapas de preprocesamiento del pipeline
    imputador = modelo_ganador.named_steps["imputador_knn"]
    escalador = modelo_ganador.named_steps["escalador"]
    clasificador = modelo_ganador.named_steps["clasificador"]

    X_train_proc = pd.DataFrame(
        escalador.transform(imputador.transform(X_train)), columns=COLUMNAS_FEATURES
    )
    X_test_proc = pd.DataFrame(
        escalador.transform(imputador.transform(X_test)), columns=COLUMNAS_FEATURES
    )

    if isinstance(clasificador, (XGBClassifier, RandomForestClassifier)):
        explainer = shap.TreeExplainer(clasificador)
        shap_exp = explainer(X_test_proc)
        # Si el modelo devuelve valores para ambas clases (n_samples, n_features, 2), tomamos clase 1
        if len(shap_exp.shape) == 3:
            shap_exp = shap_exp[:, :, 1]
    else:
        fondo = shap.kmeans(X_train_proc, 50)
        explainer = shap.KernelExplainer(
            lambda x: clasificador.predict_proba(x)[:, 1], fondo
        )
        valores_shap = explainer.shap_values(X_test_proc, nsamples=100)
        shap_exp = shap.Explanation(
            values=valores_shap,
            base_values=np.full(len(X_test_proc), explainer.expected_value),
            data=X_test_proc.values,
            feature_names=COLUMNAS_FEATURES,
        )

    plt.figure(figsize=(10, 6))
    shap.plots.beeswarm(shap_exp, show=False)
    plt.title(f"Figura 4. Explicabilidad SHAP (Beeswarm) - {nombre_ganador}", fontsize=13, pad=12)
    plt.tight_layout()

    ruta = os.path.join(DIR_RESULTADOS, "figura_4_shap_beeswarm.png")
    plt.savefig(ruta, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[GRÁFICA GUARDADA] {ruta}\n")


# ==============================================================================
# 5. GESTIÓN Y CLASIFICACIÓN DE NUEVOS PACIENTES (ESCALABILIDAD CLÍNICA)
# ==============================================================================
def _normalizar_entrada_paciente(
    datos_paciente: Union[List[float], Dict[str, float]]
) -> pd.DataFrame:
    """Convierte una lista o diccionario de 8 variables clínicas en DataFrame."""
    if isinstance(datos_paciente, dict):
        faltantes = [c for c in COLUMNAS_FEATURES if c not in datos_paciente]
        if faltantes:
            raise ValueError(f"Faltan las siguientes variables clínicas: {faltantes}")
        df_paciente = pd.DataFrame([datos_paciente])[COLUMNAS_FEATURES]
    elif isinstance(datos_paciente, (list, tuple, np.ndarray)):
        if len(datos_paciente) != len(COLUMNAS_FEATURES):
            raise ValueError(
                f"Se esperaban exactamente {len(COLUMNAS_FEATURES)} variables, "
                f"pero se recibieron {len(datos_paciente)}."
            )
        df_paciente = pd.DataFrame([datos_paciente], columns=COLUMNAS_FEATURES)
    else:
        raise TypeError("datos_paciente debe ser una lista o un diccionario.")

    return df_paciente.astype(float)


def _registro_existe(df_paciente: pd.DataFrame) -> bool:
    """
    Comprueba si el registro exacto ya existe en diabetes.csv o en
    nuevos_pacientes_diabetes.csv para bloquear duplicados.
    """
    valores_nuevo = df_paciente[COLUMNAS_FEATURES].to_numpy(dtype=float)[0]

    for ruta in (RUTA_DATASET_BASE, RUTA_NUEVOS_PACIENTES):
        if os.path.exists(ruta):
            df_existente = pd.read_csv(ruta)
            if not df_existente.empty and all(c in df_existente.columns for c in COLUMNAS_FEATURES):
                matriz_existente = df_existente[COLUMNAS_FEATURES].to_numpy(dtype=float)
                if np.any(
                    np.all(np.isclose(matriz_existente, valores_nuevo, rtol=1e-5, atol=1e-8), axis=1)
                ):
                    return True
    return False


def registrar_y_clasificar_paciente(
    datos_paciente: Union[List[float], Dict[str, float]],
    pipeline: ImbPipeline = None,
) -> Union[Dict[str, Union[str, int, float]], None]:
    """
    Verifica duplicados, transforma ceros fisiológicos a NaN para imputación KNN,
    clasifica al paciente con el modelo ganador, muestra el diagnóstico con su
    probabilidad y persiste el registro en nuevos_pacientes_diabetes.csv.
    """
    modelo = pipeline if pipeline is not None else MODELO_GANADOR_GLOBAL
    if modelo is None:
        raise RuntimeError("No hay ningún modelo entrenado en memoria.")

    df_crudo = _normalizar_entrada_paciente(datos_paciente)

    # 1. Control de duplicados
    if _registro_existe(df_crudo):
        print("[ALERTA DUPLICADO] El registro exacto ya existe en la base de datos. Registro cancelado.\n")
        return None

    # 2. Conversión de ceros fisiológicos a NaN (el Pipeline aplica KNNImputer y StandardScaler)
    df_para_inferencia = transformar_ceros_a_nan(df_crudo)

    # 3. Predicción clínica y probabilidad
    prediccion = int(modelo.predict(df_para_inferencia)[0])
    probabilidades = modelo.predict_proba(df_para_inferencia)[0]
    prob_diabetes = float(probabilidades[1] * 100)
    confianza = float(probabilidades[prediccion] * 100)
    etiqueta = "POSITIVO (Diabetes Mellitus)" if prediccion == 1 else "NEGATIVO (Sin Diabetes)"

    print("-" * 70)
    print(f"CLASIFICACIÓN DE NUEVO PACIENTE (Modelo: {NOMBRE_MODELO_GANADOR})")
    print("-" * 70)
    print(f"Diagnóstico estimado     : {etiqueta}")
    print(f"Confianza del diagnóstico: {confianza:.2f}%")
    print(f"Probabilidad de Diabetes : {prob_diabetes:.2f}%")
    print("-" * 70)

    # 4. Persistencia en nuevos_pacientes_diabetes.csv
    df_guardar = df_crudo.copy()
    df_guardar[COLUMNA_TARGET] = prediccion

    archivo_existe = os.path.exists(RUTA_NUEVOS_PACIENTES)
    df_guardar.to_csv(
        RUTA_NUEVOS_PACIENTES,
        mode="a" if archivo_existe else "w",
        header=not archivo_existe,
        index=False,
    )
    print(f"[OK] Paciente registrado en '{RUTA_NUEVOS_PACIENTES}'.\n")

    return {
        "Modelo": NOMBRE_MODELO_GANADOR,
        "Diagnostico": etiqueta,
        "Outcome": prediccion,
        "Probabilidad_Diabetes_Pct": round(prob_diabetes, 2),
    }


# ==============================================================================
# 6. EJECUCIÓN PRINCIPAL DEL TFM
# ==============================================================================
if __name__ == "__main__":
    # Fase 1: Carga y auditoría clínica (Tabla 1)
    df_base = cargar_datos(RUTA_DATASET_BASE)
    auditar_calidad_datos(df_base)

    # Fase 2: Limpieza determinista (0 fisiológico -> NaN) y división estratificada 80/20
    df_limpio = transformar_ceros_a_nan(df_base)
    X = df_limpio[COLUMNAS_FEATURES]
    y = df_limpio[COLUMNA_TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    # Fase 3: EDA (Figura 1)
    generar_figura_1_correlaciones(X_train, y_train)

    # Fase 4 y 5: Validación cruzada 10-fold (Tabla 3) y selección del ganador
    _, pipelines, NOMBRE_MODELO_GANADOR = entrenar_y_evaluar_modelos(
        X_train, y_train, X_test, y_test
    )
    MODELO_GANADOR_GLOBAL = pipelines[NOMBRE_MODELO_GANADOR]

    # Fase 6: Gráficas obligatorias para memoria y presentación (Figuras 2, 3 y 4)
    generar_figura_2_curvas_roc(pipelines, X_test, y_test)
    generar_figura_3_matriz_confusion(
        MODELO_GANADOR_GLOBAL, NOMBRE_MODELO_GANADOR, X_test, y_test
    )
    generar_figura_4_shap(
        MODELO_GANADOR_GLOBAL, NOMBRE_MODELO_GANADOR, X_train, X_test
    )

    # Fase 7: Prueba de inferencia y registro de nuevos pacientes
    paciente_prueba = {
        "Pregnancies": 3,
        "Glucose": 148,
        "BloodPressure": 76,
        "SkinThickness": 0,   # Dato faltante -> se imputará automáticamente vía KNNImputer
        "Insulin": 0,         # Dato faltante -> se imputará automáticamente vía KNNImputer
        "BMI": 34.2,
        "DiabetesPedigreeFunction": 0.587,
        "Age": 42,
    }

    print(">>> PRUEBA 1: Registro y clasificación de paciente nuevo")
    registrar_y_clasificar_paciente(paciente_prueba)

    print(">>> PRUEBA 2: Intento de registro duplicado con los mismos datos")
    registrar_y_clasificar_paciente(paciente_prueba)