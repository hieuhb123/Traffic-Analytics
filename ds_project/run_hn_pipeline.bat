@echo off
chcp 65001 >nul
title Chuoi HN: quay cam - loc khung - gan nhan - train
cd /d G:\code\traffic_anlytic
set PYTHONIOENCODING=utf-8
.venv\Scripts\python.exe ds_project\23_hn_pipeline.py --data C:\traffic_data
echo.
echo Da ket thuc. Xem C:\traffic_data\pipeline.log
