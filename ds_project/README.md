# Dự án KHDL: phát hiện và đếm xe từ camera giao thông Hà Nội

Mô hình phát hiện ô tô, xe máy, xe tải, xe buýt trên camera iHanoi. Báo cáo: `report/bao_cao.tex` → `report/bao_cao.pdf`.

## Kết quả chính

Tập đánh giá: 215 khung, 23 camera iHanoi không có trong dữ liệu huấn luyện, nhãn sửa tay. Ngưỡng 0.35. Ảnh đầu vào (cạnh dài) 640 px ở ba dòng đầu, 1280 px ở mô hình được chọn.

| Mô hình | Bỏ sót | Báo sai |
|---|---|---|
| YOLO26s, chỉ học bộ Roboflow Việt Nam | 62.8% | – |
| + 6543 ảnh nước ngoài | 55.2% | – |
| + 6503 ảnh iHanoi (nhãn YOLO26x) | 22.2% | – |
| **YOLO26s được chọn** (`runs/arch_yolo26s/weights/best.pt`) | **20.3%** | **25.2%** |

Mô hình được chọn chạy khoảng 43 khung/giây (ảnh 1280 px) trên RTX 3050 Laptop. Sai số đếm xe trên video chưa được đo.

## Các bước

| Bước | Script | Kết quả |
|---|---|---|
| EDA bộ Roboflow Việt Nam | `01_preprocess_eda.py` | `outputs/quality.json`, `eda_summary.json`, `fig_*.png` |
| Trộn các bộ công khai | `06_roadvehicle_convert.py`, `12_build_mix_dataset.py`, `14_train_mix.py` | `outputs/mix_dataset_stats.json` |
| Tập đánh giá 23 camera | `18_build_eval2.py`, `19_import_roboflow_gt.py`, `20_eval_multicam.py` | `outputs/multicam_eval.md` |
| Lọc khung iHanoi, gán nhãn, huấn luyện | `21`–`23` | `outputs/hn_vs_mix.md` |
| So sánh 6 mô hình | `25`–`27`, `30_train_frcnn.py` | `outputs/arch_compare.md`, `other_archs.md`, `arch_bootstrap.json` |
| Phân tích theo camera, cỡ xe (ảnh 1280) | `31_per_camera.py`, `33_size_miss.py` | `outputs/per_camera.json`, `size_miss.json` |
| Bảng và hình cho báo cáo | `24`, `28`, `29`, `32`, `34`, `35` | `report/tab_*.tex`, `outputs/fig_*` |

`28`, `29` và `35` chỉ đọc số liệu đã lưu, chạy được không cần GPU. Các bước còn lại cần dữ liệu không có trên git
(`data_mix_4cls/`, `data_video_eval2/`, video camera) và công cụ quay `record_direct.py` (chạy cục bộ).

## Tạo lại bảng, hình và báo cáo

```bash
python ds_project/28_fig_other_archs.py
python ds_project/29_table_models.py
python ds_project/35_report_figs.py
cd ds_project/report && xelatex bao_cao.tex && xelatex bao_cao.tex
```

## Đếm xe trên video

```bash
python video_realtime/run_video.py --source <video.mp4>
```
