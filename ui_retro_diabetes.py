"""
================================================================================
DIA-SCAN // CEMP-MIA RETRO TERMINAL UI (Pixel Art ASCII/ANSI)
Interfaz de usuario estilo Pixel Art Retro Moderno para el TFM:
Proyecto 2 - Clasificación de Enfermos Diabéticos (Pima Indians Diabetes)
================================================================================
Requiere: tfm_diabetes.py y diabetes.csv en el mismo directorio.
"""

import contextlib
import io
import os
import time
from typing import Dict, Optional

import pandas as pd
from rich import box
from rich.align import Align
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text
from sklearn.model_selection import train_test_split

# Importamos toda la lógica clínica y de ML sin duplicar código
import tfm_diabetes as backend

console = Console()

# ==============================================================================
# PALETA DE COLORES RETRO CRT / CYBER-CLÍNICO (ANSI TRUECOLOR)
# ==============================================================================
C_VERDE = "#00FF9C"     # Fósforo principal
C_CIAN = "#00E5FF"      # Acento tecnológico
C_AMBAR = "#FFB000"     # Advertencias / Métricas clave
C_ROJO = "#FF3B5C"      # Alerta / Diagnóstico positivo
C_PURPURA = "#BD93F9"   # Títulos / Badges
C_GRIS = "#6272A4"      # Bordes secundarios

# ==============================================================================
# ARTE PIXEL ART (BLOQUES UNICODE + COLORES ANSI)
# ==============================================================================
BANNER_PIXEL_ART = f"""[{C_CIAN}]
 ██████╗ ██╗ █████╗       ███████╗ ██████╗ █████╗ ███╗   ██╗
 ██╔══██╗██║██╔══██╗      ██╔════╝██╔════╝██╔══██╗████╗  ██║
 ██║  ██║██║███████║█████╗███████╗██║     ███████║██╔██╗ ██║
 ██║  ██║██║██╔══██║╚════╝╚════██║██║     ██╔══██║██║╚██╗██║
 ██████╔╝██║██║  ██║      ███████║╚██████╗██║  ██║██║ ╚████║
 ╚═════╝ ╚═╝╚═╝  ╚═╝      ╚══════╝ ╚═════╝╚═╝  ╚═╝╚═╝  ╚═══╝[/]
[{C_VERDE}] ▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄[/]
[{C_AMBAR}]  CEMP · MÁSTER EN INTELIGENCIA ARTIFICIAL · PROYECTO 2 TFM[/]
"""

SPRITE_MEDICO = f"""[{C_ROJO}]    ████    [/]
[{C_ROJO}]    ████    [/]
[{C_ROJO}]████████████[/]
[{C_ROJO}]████████████[/]
[{C_ROJO}]    ████    [/]
[{C_ROJO}]    ████    [/]"""

SPRITE_POSITIVO = f"""[{C_ROJO}]  ▄▄██████▄▄  
 ████▀▀▀▀████ 
███  ▄▄▄▄  ███
███  ████  ███
███  ▀▀▀▀  ███
 ████▄▄▄▄████ 
  ▀▀██████▀▀  [/]"""

SPRITE_NEGATIVO = f"""[{C_VERDE}]  ▄▄██████▄▄  
 ████▀▀▀▀████ 
███      ▄▄███
███  ▄▄▄█████ 
███  ▀████▀▀  
 ████▄▄▄▄████ 
  ▀▀██████▀▀  [/]"""


# ==============================================================================
# ESTADO DE LA APLICACIÓN
# ==============================================================================
class EstadoApp:
    def __init__(self) -> None:
        self.df_base: Optional[pd.DataFrame] = None
        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None
        self.y_test: Optional[pd.Series] = None
        self.tabla_auditoria: Optional[pd.DataFrame] = None
        self.tabla_cv: Optional[pd.DataFrame] = None
        self.pipelines: Dict = {}
        self.nombre_ganador: str = ""
        self.modelo_ganador = None
        self.graficas_generadas: bool = False


# ==============================================================================
# UTILIDADES VISUALES RETRO
# ==============================================================================
def limpiar_pantalla() -> None:
    console.clear()


def barra_pixel(porcentaje: float, ancho: int = 20, color: str = C_VERDE) -> str:
    """Genera una barra de progreso/métrica en bloques pixelados."""
    porcentaje = max(0.0, min(100.0, porcentaje))
    llenos = int(round((porcentaje / 100.0) * ancho))
    vacios = ancho - llenos
    return f"[{color}]{'█' * llenos}[/][{C_GRIS}]{'░' * vacios}[/]"


def dibujar_cabecera(estado: EstadoApp) -> None:
    """Renderiza el encabezado Pixel Art y la barra de estado del sistema."""
    panel_banner = Panel(
        Align.center(BANNER_PIXEL_ART),
        border_style=C_CIAN,
        box=box.DOUBLE,
        padding=(0, 2),
    )
    console.print(panel_banner)

    # Barra HUD de estado del sistema
    st_datos = f"[{C_VERDE}]● CARGADO (N={len(estado.df_base)})[/]" if estado.df_base is not None else f"[{C_AMBAR}]○ PENDIENTE[/]"
    st_modelo = f"[{C_VERDE}]★ {estado.nombre_ganador}[/]" if estado.modelo_ganador is not None else f"[{C_AMBAR}]○ SIN ENTRENAR[/]"
    st_xai = f"[{C_VERDE}]● LISTO (4 FIG)[/]" if estado.graficas_generadas else f"[{C_GRIS}]○ PENDIENTE[/]"

    hud = Table.grid(expand=True)
    hud.add_column(justify="left")
    hud.add_column(justify="center")
    hud.add_column(justify="right")
    hud.add_row(
        f"[bold white]DATASET:[/] {st_datos}",
        f"[bold white]MODELO ACTIVO:[/] {st_modelo}",
        f"[bold white]GRÁFICAS TFM:[/] {st_xai}",
    )
    console.print(Panel(hud, border_style=C_GRIS, box=box.HEAVY, padding=(0, 1)))


def pausar() -> None:
    Prompt.ask(f"\n[{C_CIAN}]▶ Presiona [bold]ENTER[/bold] para volver al menú principal[/]", default="")


# ==============================================================================
# MÓDULO 1: AUDITORÍA CLÍNICA (TABLA 1)
# ==============================================================================
def vista_auditoria(estado: EstadoApp) -> None:
    limpiar_pantalla()
    dibujar_cabecera(estado)

    if estado.df_base is None:
        with console.status(f"[{C_VERDE}]Leyendo diabetes.csv...[/]", spinner="dots12"):
            estado.df_base = backend.cargar_datos(backend.RUTA_DATASET_BASE)
            with contextlib.redirect_stdout(io.StringIO()):
                estado.tabla_auditoria = backend.auditar_calidad_datos(estado.df_base)
            time.sleep(0.4)

    total = len(estado.df_base)
    conteo = estado.df_base[backend.COLUMNA_TARGET].value_counts()
    neg, pos = int(conteo.get(0, 0)), int(conteo.get(1, 0))
    pct_neg, pct_pos = (neg / total * 100), (pos / total * 100)

    # Panel de balanceo de clases
    resumen_clases = (
        f"[bold white]TOTAL REGISTROS (N):[/] [{C_CIAN}]{total}[/]\n\n"
        f"[{C_VERDE}]NEGATIVOS (0):[/] {neg:3d} ({pct_neg:5.2f}%)  {barra_pixel(pct_neg, 24, C_VERDE)}\n"
        f"[{C_ROJO}]POSITIVOS (1):[/] {pos:3d} ({pct_pos:5.2f}%)  {barra_pixel(pct_pos, 24, C_ROJO)}"
    )
    console.print(
        Panel(
            resumen_clases,
            title=f"[bold {C_AMBAR}] ◈ DISTRIBUCIÓN DE CLASES (DESBALANCEO) ◈ [/]",
            border_style=C_AMBAR,
            box=box.DOUBLE_EDGE,
        )
    )

    # Tabla 1 estilizada
    tabla = Table(
        title=f"[bold {C_CIAN}]TABLA 1 · AUDITORÍA DE CEROS FISIOLÓGICOS (DATOS FALTANTES)[/]",
        box=box.HEAVY_HEAD,
        border_style=C_CIAN,
        expand=True,
    )
    tabla.add_column("VARIABLE CLÍNICA", style="bold white")
    tabla.add_column("CEROS (n)", justify="right", style=C_AMBAR)
    tabla.add_column("% FALTANTE", justify="right")
    tabla.add_column("NIVEL DE AUSENCIA (PIXEL)", justify="left")
    tabla.add_column("TRATAMIENTO PIPELINE", style=C_VERDE)

    for _, fila in estado.tabla_auditoria.iterrows():
        pct = float(fila["Pct_Faltantes_Real"])
        color_pct = C_ROJO if pct > 20 else (C_AMBAR if pct > 0 else C_VERDE)
        tabla.add_row(
            str(fila["Variable"]),
            str(fila["Valores_Cero_n"]),
            f"[{color_pct}]{pct:5.2f}%[/]",
            barra_pixel(pct, 16, color_pct),
            str(fila["Tratamiento"]),
        )

    console.print(tabla)
    pausar()


# ==============================================================================
# MÓDULO 2: ENTRENAMIENTO Y VALIDACIÓN CRUZADA 10-FOLD (TABLA 3)
# ==============================================================================
def vista_entrenamiento(estado: EstadoApp) -> None:
    limpiar_pantalla()
    dibujar_cabecera(estado)

    if estado.df_base is None:
        estado.df_base = backend.cargar_datos(backend.RUTA_DATASET_BASE)

    with Progress(
        SpinnerColumn(spinner_name="bouncingBar", style=C_VERDE),
        TextColumn(f"[bold {C_CIAN}]{{task.description}}[/]"),
        BarColumn(bar_width=35, complete_style=C_VERDE, finished_style=C_CIAN),
        console=console,
    ) as progress:
        t1 = progress.add_task("Limpieza 0->NaN y Split Estratificado 80/20...", total=100)
        df_limpio = backend.transformar_ceros_a_nan(estado.df_base)
        X = df_limpio[backend.COLUMNAS_FEATURES]
        y = df_limpio[backend.COLUMNA_TARGET]
        estado.X_train, estado.X_test, estado.y_train, estado.y_test = train_test_split(
            X, y, test_size=0.20, random_state=backend.RANDOM_STATE, stratify=y
        )
        progress.update(t1, completed=100)

        t2 = progress.add_task("Entrenando 5 Pipelines (KNN+Scaler+SMOTE) en CV 10-Fold...", total=100)
        with contextlib.redirect_stdout(io.StringIO()):
            tabla_cv, pipelines, ganador = backend.entrenar_y_evaluar_modelos(
                estado.X_train, estado.y_train, estado.X_test, estado.y_test
            )
        estado.tabla_cv = tabla_cv
        estado.pipelines = pipelines
        estado.nombre_ganador = ganador
        estado.modelo_ganador = pipelines[ganador]

        # Sincronizar globals del backend para inferencia
        backend.MODELO_GANADOR_GLOBAL = estado.modelo_ganador
        backend.NOMBRE_MODELO_GANADOR = ganador
        progress.update(t2, completed=100)

    # Desplegar Tabla 3 en estilo retro
    tabla = Table(
        title=f"[bold {C_VERDE}]TABLA 3 · BENCHMARK VALIDACIÓN CRUZADA ESTRATIFICADA (10 PLIEGUES)[/]",
        box=box.DOUBLE_EDGE,
        border_style=C_VERDE,
        expand=True,
    )
    tabla.add_column("MODELO", style="bold white")
    tabla.add_column("ACC %", justify="right")
    tabla.add_column("PREC %", justify="right")
    tabla.add_column("RECALL %", justify="right", style=C_AMBAR)
    tabla.add_column("ESPEC %", justify="right")
    tabla.add_column("F1 %", justify="right")
    tabla.add_column("AUC-ROC", justify="right", style=C_CIAN)
    tabla.add_column("SCORE VISUAL", justify="left")

    for idx, fila in estado.tabla_cv.iterrows():
        es_ganador = idx == 0
        etiqueta = f"[{C_AMBAR}]★ {fila['Modelo']}[/]" if es_ganador else str(fila["Modelo"])
        auc_val = float(fila["AUC-ROC"])
        tabla.add_row(
            etiqueta,
            f"{fila['Accuracy (%)']:.2f}",
            f"{fila['Precisión (%)']:.2f}",
            f"{fila['Sensibilidad / Recall (%)']:.2f}",
            f"{fila['Especificidad (%)']:.2f}",
            f"{fila['F1-Score (%)']:.2f}",
            f"{auc_val:.4f}",
            barra_pixel(auc_val * 100, 14, C_AMBAR if es_ganador else C_CIAN),
        )

    console.print("\n", tabla)
    console.print(
        Panel(
            Align.center(
                f"[bold {C_VERDE}]✔ MODELO GANADOR SELECCIONADO:[/] [bold {C_AMBAR}]{estado.nombre_ganador}[/]\n"
                f"[{C_GRIS}]Tabla exportada a {backend.DIR_RESULTADOS}/tabla_3_resultados_cv10.csv[/]"
            ),
            border_style=C_AMBAR,
            box=box.HEAVY,
        )
    )
    pausar()


# ==============================================================================
# MÓDULO 3: GENERACIÓN DE FIGURAS DEL TFM (FIGURAS 1 A 4 + SHAP)
# ==============================================================================
def vista_graficas(estado: EstadoApp) -> None:
    limpiar_pantalla()
    dibujar_cabecera(estado)

    if estado.modelo_ganador is None:
        console.print(
            Panel(
                f"[bold {C_ROJO}]⚠ ERROR DE SECUENCIA:[/] Primero ejecuta la opción [bold][2] ENTRENAR MODELOS[/].",
                border_style=C_ROJO,
            )
        )
        pausar()
        return

    os.makedirs(backend.DIR_RESULTADOS, exist_ok=True)
    with Progress(
        SpinnerColumn(spinner_name="dots", style=C_PURPURA),
        TextColumn(f"[bold {C_PURPURA}]{{task.description}}[/]"),
        BarColumn(bar_width=35, complete_style=C_PURPURA),
        console=console,
    ) as progress:
        task = progress.add_task("Generando Figura 1: Heatmap de correlaciones...", total=4)
        with contextlib.redirect_stdout(io.StringIO()):
            backend.generar_figura_1_correlaciones(estado.X_train, estado.y_train)
        progress.advance(task)

        progress.update(task, description="Generando Figura 2: Curvas ROC comparativas...")
        with contextlib.redirect_stdout(io.StringIO()):
            backend.generar_figura_2_curvas_roc(estado.pipelines, estado.X_test, estado.y_test)
        progress.advance(task)

        progress.update(task, description="Generando Figura 3: Matriz de confusión...")
        with contextlib.redirect_stdout(io.StringIO()):
            backend.generar_figura_3_matriz_confusion(
                estado.modelo_ganador, estado.nombre_ganador, estado.X_test, estado.y_test
            )
        progress.advance(task)

        progress.update(task, description="Calculando explicabilidad XAI (Figura 4: SHAP Beeswarm)...")
        with contextlib.redirect_stdout(io.StringIO()):
            backend.generar_figura_4_shap(
                estado.modelo_ganador, estado.nombre_ganador, estado.X_train, estado.X_test
            )
        progress.advance(task)

    estado.graficas_generadas = True

    resumen = (
        f"[{C_VERDE}]✔ Figura 1:[/] {backend.DIR_RESULTADOS}/figura_1_correlaciones.png\n"
        f"[{C_VERDE}]✔ Figura 2:[/] {backend.DIR_RESULTADOS}/figura_2_curvas_roc.png\n"
        f"[{C_VERDE}]✔ Figura 3:[/] {backend.DIR_RESULTADOS}/figura_3_matriz_confusion.png\n"
        f"[{C_VERDE}]✔ Figura 4:[/] {backend.DIR_RESULTADOS}/figura_4_shap_beeswarm.png"
    )
    console.print(
        Panel(
            resumen,
            title=f"[bold {C_PURPURA}] ◈ GRÁFICAS DE ALTA RESOLUCIÓN (300 DPI) GENERADAS ◈ [/]",
            border_style=C_PURPURA,
            box=box.DOUBLE,
        )
    )
    pausar()


# ==============================================================================
# MÓDULO 4: DIAGNÓSTICO DE NUEVO PACIENTE (CON CONTROL DE DUPLICADOS)
# ==============================================================================
def vista_nuevo_paciente(estado: EstadoApp) -> None:
    limpiar_pantalla()
    dibujar_cabecera(estado)

    if estado.modelo_ganador is None:
        console.print(
            Panel(
                f"[bold {C_ROJO}]⚠ MODELO NO ENTRENADO:[/] Ejecuta la opción [bold][2][/] antes de diagnosticar.",
                border_style=C_ROJO,
            )
        )
        pausar()
        return

    console.print(
        Panel(
            f"[bold {C_CIAN}]INGRESO DE BIOMARCADORES CLÍNICOS[/]\n"
            f"[{C_GRIS}]Escribe [bold white]demo[/] en el primer campo para cargar un paciente de prueba (con ceros imputables).[/]",
            border_style=C_CIAN,
            box=box.HEAVY,
        )
    )

    primer_valor = Prompt.ask(f"[{C_VERDE}]1/8 · Pregnancies (Embarazos)[/] o [bold]demo[/]", default="demo")

    if primer_valor.strip().lower() == "demo":
        paciente = {
            "Pregnancies": 3.0,
            "Glucose": 148.0,
            "BloodPressure": 76.0,
            "SkinThickness": 0.0,  # Se imputará automáticamente vía KNN
            "Insulin": 0.0,        # Se imputará automáticamente vía KNN
            "BMI": 34.2,
            "DiabetesPedigreeFunction": 0.587,
            "Age": 42.0,
        }
        console.print(f"\n[{C_AMBAR}]▶ Cargado perfil DEMO (SkinThickness=0 e Insulin=0 para validar imputación KNN).[/]\n")
    else:
        try:
            paciente = {
                "Pregnancies": float(primer_valor),
                "Glucose": float(Prompt.ask(f"[{C_VERDE}]2/8 · Glucose (mg/dL, 0 si falta)[/]")),
                "BloodPressure": float(Prompt.ask(f"[{C_VERDE}]3/8 · BloodPressure (mm Hg, 0 si falta)[/]")),
                "SkinThickness": float(Prompt.ask(f"[{C_VERDE}]4/8 · SkinThickness (mm, 0 si falta)[/]")),
                "Insulin": float(Prompt.ask(f"[{C_VERDE}]5/8 · Insulin (uU/mL, 0 si falta)[/]")),
                "BMI": float(Prompt.ask(f"[{C_VERDE}]6/8 · BMI (kg/m², 0 si falta)[/]")),
                "DiabetesPedigreeFunction": float(Prompt.ask(f"[{C_VERDE}]7/8 · DiabetesPedigreeFunction[/]")),
                "Age": float(Prompt.ask(f"[{C_VERDE}]8/8 · Age (Años)[/]")),
            }
        except ValueError:
            console.print(f"\n[bold {C_ROJO}]✖ Error: Todos los biomarcadores deben ser valores numéricos.[/]")
            pausar()
            return

    with console.status(f"[{C_CIAN}]Ejecutando Pipeline anti-leakage y verificación de duplicados...[/]", spinner="aesthetic"):
        with contextlib.redirect_stdout(io.StringIO()):
            resultado = backend.registrar_y_clasificar_paciente(paciente, pipeline=estado.modelo_ganador)
        time.sleep(0.5)

    if resultado is None:
        console.print(
            Panel(
                Align.center(
                    f"[bold {C_AMBAR}]⚠ ALERTA DE INTEGRIDAD: REGISTRO DUPLICADO DETECTADO ⚠[/]\n\n"
                    f"[white]Este paciente exacto ya figura en [bold]diabetes.csv[/] o en "
                    f"[bold]{backend.RUTA_NUEVOS_PACIENTES}[/].\nOperación bloqueada para preservar la calidad de los datos.[/]"
                ),
                border_style=C_AMBAR,
                box=box.DOUBLE,
            )
        )
    else:
        es_pos = resultado["Outcome"] == 1
        prob = float(resultado["Probabilidad_Diabetes_Pct"])
        color_res = C_ROJO if es_pos else C_VERDE
        sprite = SPRITE_POSITIVO if es_pos else SPRITE_NEGATIVO

        detalle = (
            f"[bold {color_res}]DIAGNÓSTICO:[/] [bold white]{resultado['Diagnostico']}[/]\n"
            f"[bold {C_CIAN}]MODELO ACTIVO:[/] {resultado['Modelo']}\n\n"
            f"[bold white]RIESGO DE DIABETES:[/] [{color_res}]{prob:.2f}%[/]\n"
            f"{barra_pixel(prob, 28, color_res)}\n\n"
            f"[{C_VERDE}]✔ Registro guardado en {backend.RUTA_NUEVOS_PACIENTES}[/]"
        )
        grid = Table.grid(padding=(0, 3))
        grid.add_row(sprite, detalle)
        console.print(
            Panel(
                grid,
                title=f"[bold {color_res}] ◈ RESULTADO DEL CRIBADO CLÍNICO ◈ [/]",
                border_style=color_res,
                box=box.DOUBLE,
            )
        )

    pausar()


# ==============================================================================
# MÓDULO 5: HISTORIAL DE NUEVOS PACIENTES
# ==============================================================================
def vista_historial(estado: EstadoApp) -> None:
    limpiar_pantalla()
    dibujar_cabecera(estado)

    if not os.path.exists(backend.RUTA_NUEVOS_PACIENTES):
        console.print(
            Panel(
                f"[{C_AMBAR}]Aún no se han registrado pacientes nuevos en '{backend.RUTA_NUEVOS_PACIENTES}'.[/]",
                border_style=C_AMBAR,
            )
        )
        pausar()
        return

    df_hist = pd.read_csv(backend.RUTA_NUEVOS_PACIENTES)
    tabla = Table(
        title=f"[bold {C_CIAN}]HISTORIAL DE NUEVOS PACIENTES ({len(df_hist)} REGISTROS)[/]",
        box=box.HEAVY_HEAD,
        border_style=C_CIAN,
        expand=True,
    )
    for col in df_hist.columns:
        tabla.add_column(col, justify="right")

    for _, fila in df_hist.iterrows():
        valores = []
        for col in df_hist.columns:
            val = fila[col]
            if col == backend.COLUMNA_TARGET:
                valores.append(f"[bold {C_ROJO}]POSITIVO (1)[/]" if int(val) == 1 else f"[bold {C_VERDE}]NEGATIVO (0)[/]")
            else:
                valores.append(f"{val:.2f}" if isinstance(val, float) else str(val))
        tabla.add_row(*valores)

    console.print(tabla)
    pausar()


# ==============================================================================
# BUCLE PRINCIPAL DE LA TERMINAL RETRO
# ==============================================================================
def ejecutar_ui() -> None:
    estado = EstadoApp()

    while True:
        limpiar_pantalla()
        dibujar_cabecera(estado)

        menu_texto = (
            f"[bold {C_VERDE}][1][/] [bold white]AUDITORÍA CLÍNICA[/]       [{C_GRIS}]· Cargar diabetes.csv y generar Tabla 1[/]\n"
            f"[bold {C_VERDE}][2][/] [bold white]ENTRENAR & EVALUAR IA[/]   [{C_GRIS}]· CV 10-Fold (LR, RF, XGB, SVM, MLP) + Tabla 3[/]\n"
            f"[bold {C_VERDE}][3][/] [bold white]GENERAR GRÁFICAS TFM[/]    [{C_GRIS}]· Figuras 1–4 (Heatmap, ROC, Matriz, SHAP)[/]\n"
            f"[bold {C_VERDE}][4][/] [bold white]CLASIFICAR PACIENTE[/]     [{C_GRIS}]· Inferencia KNN+ML y control de duplicados[/]\n"
            f"[bold {C_VERDE}][5][/] [bold white]HISTORIAL DE PACIENTES[/]  [{C_GRIS}]· Consultar nuevos_pacientes_diabetes.csv[/]\n"
            f"[bold {C_ROJO}][0][/] [bold white]SALIR DEL SISTEMA[/]       [{C_GRIS}]· Cerrar terminal DIA-SCAN[/]"
        )

        layout_menu = Table.grid(padding=(0, 3))
        layout_menu.add_row(
            Panel(SPRITE_MEDICO, border_style=C_ROJO, box=box.ROUNDED, title=f"[{C_ROJO}]MED-AI[/]"),
            Panel(menu_texto, border_style=C_VERDE, box=box.DOUBLE_EDGE, title=f"[bold {C_VERDE}] ◈ MENÚ DE COMANDOS ◈ [/]"),
        )
        console.print(Align.center(layout_menu))

        opcion = Prompt.ask(
            f"\n[bold {C_CIAN}]DIA-SCAN://SELECCIONA OPCIÓN[/]",
            choices=["0", "1", "2", "3", "4", "5"],
            default="1",
        )

        if opcion == "1":
            vista_auditoria(estado)
        elif opcion == "2":
            vista_entrenamiento(estado)
        elif opcion == "3":
            vista_graficas(estado)
        elif opcion == "4":
            vista_nuevo_paciente(estado)
        elif opcion == "5":
            vista_historial(estado)
        elif opcion == "0":
            limpiar_pantalla()
            console.print(
                Panel(
                    Align.center(f"[bold {C_VERDE}]SESIÓN FINALIZADA · DIA-SCAN CEMP-MIA OFFLINE[/]"),
                    border_style=C_GRIS,
                    box=box.DOUBLE,
                )
            )
            break


if __name__ == "__main__":
    ejecutar_ui()