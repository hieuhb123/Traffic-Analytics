# Dự án KHDL: phát hiện và đếm xe (dữ liệu Roboflow)

Dự án đi theo quy trình 7 bước của môn học. Dữ liệu chính là bộ Roboflow
`vietnam-vehicle-detection` v1 trong thư mục `data/`. Video iHanoi không có nhãn nên
chỉ dùng để kiểm tra mô hình. Bộ 534 ảnh (Kaggle *Cars Detection*, thư mục `data_1/`)
dùng làm baseline và để đánh giá chéo.

| Bước | Ở đâu |
|---|---|
| 1. Xác định bài toán | `report/bao_cao.tex`, mục 1 |
| 2. Thu thập dữ liệu, đánh giá chất lượng | `01_preprocess_eda.py` → `outputs/quality.json` |
| 3. Tiền xử lý, feature engineering | `01_preprocess_eda.py` → `outputs/boxes.csv`, `outputs/images.csv` |
| 4. EDA | `01_preprocess_eda.py` → `outputs/eda_summary.json`, `outputs/fig_*.png` |
| 5. Mô hình, tối ưu ngưỡng, so sánh | `02_evaluate.py`, `04_plot_training.py` (huấn luyện: `train_vehicle_v1.ipynb`) |
| 6. Đánh giá, baseline, hạn chế | `02_evaluate.py` → `outputs/eval_results.json`; `03_ihanoi_video_check.py` |
| 2–4, 6 cho bộ 534 ảnh | `05_data1_analysis.py` → `outputs/data1_*.json`, `outputs/cross_dataset.json` |
| 7. Kết luận, trình bày | `report/bao_cao.tex` → `report/bao_cao.pdf` |

## Chạy lại

Chạy từ thư mục gốc repo, theo thứ tự (CPU chạy được):

```bash
python ds_project/01_preprocess_eda.py          # ~30 giây
python ds_project/02_evaluate.py                # ~8 phút, tải yolo26s.pt (COCO) lần đầu
python ds_project/03_ihanoi_video_check.py --video video_realtime/Sequence.mp4   # ~3 phút
python ds_project/04_plot_training.py
python ds_project/05_data1_analysis.py          # ~2 phút; cần output của 01 và 02
cd ds_project/report && xelatex bao_cao.tex && xelatex bao_cao.tex
```

`02` và `03` tải trọng số `yolo26s.pt` vào thư mục đang đứng. Nên chạy từ một thư mục
tạm, hoặc xóa file này sau khi chạy để khỏi commit nhầm.

## Kết quả chính

- Tập test 302 ảnh: mAP@50 = 0.867, mAP@50–95 = 0.669. COCO gốc chưa fine-tune
  đạt 0.668; mô hình fine-tune trên bộ 534 ảnh đạt 0.519.
- Ngưỡng tin cậy tối ưu chọn trên validation: 0.58 (F1 trên test 0.843).
- Đánh giá chéo trên test bộ 534 ảnh (53 ảnh): COCO gốc 0.772, mô hình bộ 534 ảnh
  0.569, mô hình Roboflow chỉ 0.150. Mô hình Roboflow chỉ giỏi trong miền dữ liệu
  của nó (xe nhỏ, camera cố định), bỏ sót xe cận cảnh.
- Bộ 534 ảnh sạch: không lỗi nhãn, không ảnh trùng (kiểm tra bằng pHash trên phần
  ảnh thật, bỏ viền letterbox).
- Trên video iHanoi: mô hình chỉ phát hiện trung bình 0.75 xe/khung, còn COCO gốc
  phát hiện 10.5 xe/khung. Cần dữ liệu có nhãn giống camera iHanoi.
