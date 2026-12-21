@echo off
rem Train 5 kien truc cung cong thuc roi cham tat ca (khoang 20 gio tren RTX 3050). Chay lai duoc: bo qua model da xong, train tiep model dang do.
cd /d %~dp0..
for %%A in (yolo26s yolov8s yolo11s yolo26n yolo26m) do (
  .venv\Scripts\python.exe ds_project\25_arch_compare.py --train %%A >> runs\logs\arch_train_%%A.log 2>&1
)
.venv\Scripts\python.exe ds_project\25_arch_compare.py --ft >> runs\logs\arch_compare_ft.log 2>&1
