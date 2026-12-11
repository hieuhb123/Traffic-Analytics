# Đánh giá định lượng trên khung hình video camera (100 khung hình)

Nhãn chuẩn: **tay**

50 khung hình cách đều / video, conf 0.35, ghép box IoU ≥ 0.5 (xe máy ≥ 0.3: box model VN bao cả người lái, nhãn COCO chỉ bao xe), bỏ qua xe cao < 12px.
Mỗi ô: **bỏ sót % / nhầm lớp % / báo sai %**
- bỏ sót % = xe thật không có box nào ÷ số xe thật của lớp
- nhầm lớp % = xe thật có box nhưng sai lớp ÷ số xe thật của lớp
- báo sai % = box của model không đúng (không phải xe, hoặc là xe lớp khác) ÷ số box model gán lớp đó
- `vehicle` = ô tô + truck + bus. Ô trống: model không có lớp đó.

## Minh Khai - Tam Trinh (C140.15-PTZ)

| Model | xe máy | vehicle | ô tô | truck | bus |
|---|---|---|---|---|---|
| vehicledataset | 23.5% / 2.6% / 32.1% | 35.9% / 0% / 41.7% |  |  |  |
| tesi |  | 34.9% / 0% / 29.5% |  |  |  |
| roboflow | 64.4% / 0.1% / 5% |  | 79.9% / 0% / 18.2% | 73.1% / 15% / 17.4% | 66.7% / 11.1% / 83.8% |
| bd | 86.5% / 0% / 19.9% |  | 60.9% / 0% / 7.1% | 78.1% / 9.4% / 4.8% | 59.3% / 14.8% / 46.2% |
| coco yolo26s | 59.7% / 0.2% / 2.6% |  | 67.5% / 0.3% / 11.4% | 70.6% / 5.6% / 22.4% | 48.1% / 0% / 51.7% |
| mix (VN+BD+vehicleds+tesi) | 50.4% / 0.6% / 8.7% |  | 44% / 0% / 11.1% | 50% / 24.4% / 0% | 59.3% / 0% / 74.4% |

Số xe thật (GT): ô tô 673, xe máy 1131, truck 160, bus 27

## CATP_Phan Đình Phùng - Cửa Bắc (C053.07-OD)

| Model | xe máy | vehicle | ô tô | truck | bus |
|---|---|---|---|---|---|
| vehicledataset | 24.3% / 1.8% / 22.7% | 29.3% / 0.4% / 14.1% |  |  |  |
| tesi |  | 24.1% / 0% / 14.1% |  |  |  |
| roboflow | 59.8% / 0% / 5.3% |  | 64.7% / 0.4% / 3.7% | 56.7% / 13.3% / 25% | 40% / 0% / 50% |
| bd | 63.2% / 0.3% / 6.5% |  | 59.4% / 0.6% / 3.2% | 70% / 13.3% / 37.5% | 40% / 0% / 40% |
| coco yolo26s | 48.1% / 0% / 3.6% |  | 40.6% / 1.3% / 2.3% | 43.3% / 13.3% / 35% | 40% / 0% / 0% |
| mix (VN+BD+vehicleds+tesi) | 57.5% / 0.3% / 2.7% |  | 51.1% / 0.8% / 1.9% | 50% / 0% / 34.8% | 20% / 20% / 33.3% |

Số xe thật (GT): ô tô 524, xe máy 671, truck 30, bus 10

## Tổng 2 video

| Model | xe máy | vehicle | ô tô | truck | bus |
|---|---|---|---|---|---|
| vehicledataset | 23.8% / 2.3% / 28.9% | 33.3% / 0.1% / 32.6% |  |  |  |
| tesi |  | 30.6% / 0% / 23.5% |  |  |  |
| roboflow | 62.7% / 0.1% / 5.1% |  | 73.3% / 0.2% / 10.4% | 70.5% / 14.7% / 20% | 59.5% / 8.1% / 75.5% |
| bd | 77.8% / 0.1% / 12.1% |  | 60.2% / 0.3% / 5.4% | 76.8% / 10% / 13.8% | 54.1% / 10.8% / 43.5% |
| coco yolo26s | 55.4% / 0.1% / 3% |  | 55.7% / 0.8% / 6.3% | 66.3% / 6.8% / 26.1% | 45.9% / 0% / 42.9% |
| mix (VN+BD+vehicleds+tesi) | 53.1% / 0.5% / 6.8% |  | 47.1% / 0.3% / 7.6% | 50% / 20.5% / 12.5% | 48.6% / 5.4% / 67.3% |

Số xe thật (GT): ô tô 1197, xe máy 1802, truck 190, bus 37

## Tổng 2 video — chỉ xe gần (box cao ≥ 48px)

| Model | xe máy | vehicle | ô tô | truck | bus |
|---|---|---|---|---|---|
| vehicledataset | 19.6% / 1.5% / 40.5% | 29.5% / 0% / 46% |  |  |  |
| tesi |  | 20.8% / 0% / 35.2% |  |  |  |
| roboflow | 54.7% / 0% / 7.4% |  | 53.6% / 0.4% / 12.7% | 59.1% / 20.4% / 20% | 50% / 10% / 75.5% |
| bd | 77% / 0.2% / 19.6% |  | 34.1% / 0.6% / 6.4% | 70.8% / 11.7% / 14.3% | 43.3% / 13.3% / 43.5% |
| coco yolo26s | 39.9% / 0% / 3.9% |  | 25% / 1.5% / 7% | 55.5% / 7.3% / 26.1% | 33.3% / 0% / 42.9% |
| mix (VN+BD+vehicleds+tesi) | 38.9% / 0.2% / 9.2% |  | 23.4% / 0.7% / 8.9% | 38% / 23.4% / 13.1% | 36.7% / 6.7% / 65.3% |

Số xe thật (GT): ô tô 539, xe máy 992, truck 137, bus 30

Lưu ý khi đọc:
- Nhãn nháp sinh từ yolo26x (họ COCO) nên có lợi cho `coco yolo26s` (cùng kiểu vẽ box); các model VN bị thiệt một phần do khác kiểu box.
- Phần lớn xe bị bỏ sót là xe nhỏ/ở xa (box cao < 96px), model chạy imgsz 640 trên khung 1280x720. Bảng "chỉ xe gần" gần với những gì mắt người thấy khi xem video.
- Khung hình hỏng (xám/đứng hình) bị loại tự động, khung nhòe/vỡ loại bằng mắt (`data_video_eval/exclude.txt`). Cam Minh Khai - Tam Trinh mất tín hiệu ~75% thời gian quay, 50 khung chủ yếu lấy trong ~2 phút đầu nên ít đa dạng.

Số liệu chi tiết (đúng / bỏ sót / nhầm lớp / báo sai theo số lượng): `video_frame_eval.csv`, `video_frame_eval.json`.
Nhận xét định tính gốc: `video_qualitative_eval.md` (không thay đổi).
