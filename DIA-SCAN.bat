@echo off
title DIA-SCAN // CEMP-MIA RETRO TERMINAL
cd /d "C:\Users\Usuario Hp\Desktop\CEMP\Proyecto_TFM_Diabetes"
chcp 65001 >nul
call venv\Scripts\activate
python ui_retro_diabetes.py
