# Đánh giá định tính trên video thực tế (2026-12-09)

Người đánh giá xem trực tiếp kết quả phát hiện (`video_realtime/run_video.py`, conf 0.35, ByteTrack)
trên hai video camera giao thông Hà Nội:
- `video_realtime/Truong trinh - giai phong 16-21-25 17-30-00.mp4`
- `video_realtime/Giai Phong - Tuong Mai 15-07-53 16-12-00.mp4`

Bảng gốc: `video_qualitative_eval.csv`. Ô trống là lớp model không có, hoặc chưa được nhận xét.

| Model (run) | Lớp của model | xe máy | vehicle | ô tô | truck | bus |
|---|---|---|---|---|---|---|
| vehicledataset (`runs/vehicleds_2cls_yolo26s`) | motorcycle, vehicle | nhận diện rất tốt | nhận diện đúng hết, không bỏ sót xe nào | | | |
| tesi (`runs/tesi_1cls_yolo26s`) | vehicle (bus gộp vào) | | nhận diện đúng hết, không bỏ sót xe nào | | | không nhận diện được |
| roboflow (`runs/vehicle_v1_yolo26s`) | car, motorcycle, truck, bus | ổn | | ổn | ổn | ổn |
| bd (`runs/roadvehicle_4cls_yolo26s`) | car, motorcycle, truck, bus | rất yếu | | ổn | yếu | tốt |

Ghi chú:
- `vehicle` của vehicledataset gồm ô tô con, xe tải và xe buýt (dataset gốc không tách riêng).
- Model tesi không có lớp xe máy nhưng trên video có gán xe máy vào `vehicle`.
- Không có nhận xét video cho COCO gốc (`yolo26s.pt`) và KITTI (`runs/kitti_4cls_yolo26s`).
- Đối chiếu với số liệu định lượng: `roadvehicle_cross_eval.json`, `vehicleds_tesi_cross_eval.json`.
