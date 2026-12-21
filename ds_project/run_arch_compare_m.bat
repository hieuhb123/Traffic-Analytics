@echo off
rem YOLO26m o batch 8 can 4.85 GB > 4 GB VRAM (tran sang RAM, cham 12 lan) -> train lai o batch 4, roi cham tat ca.
cd /d %~dp0..
.venv\Scripts\python.exe ds_project\25_arch_compare.py --train yolo26m --batch 4 >> runs\logs\arch_train_yolo26m_b4.log 2>&1
.venv\Scripts\python.exe ds_project\25_arch_compare.py --ft >> runs\logs\arch_compare_ft.log 2>&1
