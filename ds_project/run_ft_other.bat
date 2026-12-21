@echo off
rem Fine-tune 2 mo hinh ngoai YOLO cung du lieu tron + HN, anh 640, roi cham. Chay lai duoc (train tiep phan dang do).
cd /d %~dp0..
set PYTHONIOENCODING=utf-8
.venv\Scripts\python.exe ds_project\30_train_frcnn.py >> runs\logs\arch_train_frcnn.log 2>&1
.venv\Scripts\python.exe ds_project\30_train_frcnn.py --val-only runs\arch_frcnn_mbv3\weights\best.pt --data data_mix_4cls\data.yaml --split test --out runs\arch_frcnn_mbv3\vn_test.json >> runs\logs\arch_train_frcnn.log 2>&1
.venv\Scripts\python.exe ds_project\25_arch_compare.py --train rtdetr-l --batch 4 --epochs 15 >> runs\logs\arch_train_rtdetr.log 2>&1
.venv\Scripts\python.exe ds_project\25_arch_compare.py --ft >> runs\logs\arch_compare_ft.log 2>&1
.venv\Scripts\python.exe ds_project\27_other_archs.py >> runs\logs\other_archs_ft.log 2>&1
