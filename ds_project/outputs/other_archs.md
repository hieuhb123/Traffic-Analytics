# Các họ mô hình khác YOLO (trọng số COCO) trên tập đánh giá 2

Ô: bỏ sót % / báo sai % (cả 4 lớp). ms = trung vị thời gian thật mỗi ảnh (batch 1, FP32).

| Mô hình | Họ | Tham số (M) | Ảnh | ms | FPS | conf 0.35 | ngưỡng tốt nhất (bỏ sót + báo sai nhỏ nhất) |
|---|---|---|---|---|---|---|---|
| Faster R-CNN R50-FPN v2 | Hai bước | 43.7 | 640 | 84.7 | 11.8 | 31.9 / 36.3 | 39.2 / 27.1 (conf 0.5) |
| Faster R-CNN R50-FPN v2 | Hai bước | 43.7 | 1280 | 161.6 | 6.2 | 19.4 / 41.0 | 25.1 / 31.1 (conf 0.5) |
| Faster R-CNN MobileNetV3-FPN | Hai bước | 19.4 | 640 | 24.8 | 40.3 | 76.8 / 55.3 | 82.5 / 39.7 (conf 0.5) |
| Faster R-CNN MobileNetV3-FPN | Hai bước | 19.4 | 1280 | 38.1 | 26.2 | 47.7 / 44.8 | 56.9 / 31.0 (conf 0.5) |
| RetinaNet R50-FPN v2 | Một bước, anchor | 38.2 | 640 | 42.0 | 23.8 | 71.4 / 28.9 | 79.2 / 18.7 (conf 0.4) |
| RetinaNet R50-FPN v2 | Một bước, anchor | 38.2 | 1280 | 121.2 | 8.2 | 45.4 / 28.2 | 45.4 / 28.2 (conf 0.35) |
| FCOS R50-FPN | Một bước, không anchor | 32.3 | 640 | 40.0 | 25.0 | 52.6 / 50.2 | 62.9 / 35.9 (conf 0.4) |
| FCOS R50-FPN | Một bước, không anchor | 32.3 | 1280 | 116.3 | 8.6 | 22.5 / 60.9 | 54.7 / 20.8 (conf 0.5) |
| SSD300 VGG16 | Một bước, nhẹ | 35.6 | 300 | 36.3 | 27.6 | 86.8 / 18.9 | 91.1 / 13.5 (conf 0.5) |
| SSDlite320 MobileNetV3 | Một bước, rất nhẹ | 3.4 | 320 | 37.1 | 26.9 | 95.5 / 31.8 | 96.7 / 23.5 (conf 0.5) |
| YOLO26s (COCO) | YOLO (đối chiếu) | 10.0 | 640 | 8.7 | 115.2 | 56.5 / 11.2 | 41.2 / 18.7 (conf 0.2) |
| YOLO26s (COCO) | YOLO (đối chiếu) | 10.0 | 1280 | 23.5 | 42.6 | 38.6 / 11.6 | 26.5 / 19.1 (conf 0.25) |
| YOLO26s (fine-tune) | YOLO (đối chiếu) | 10.0 | 640 | 8.5 | 117.7 | 19.8 / 21.4 | 22.0 / 18.9 (conf 0.4) |
| YOLO26s (fine-tune) | YOLO (đối chiếu) | 10.0 | 1280 | 23.1 | 43.3 | 20.3 / 25.2 | 29.0 / 16.3 (conf 0.5) |
| YOLOv8s (fine-tune) | YOLO (đối chiếu) | 11.1 | 640 | 8.3 | 119.8 | 22.6 / 20.9 | 22.6 / 20.9 (conf 0.35) |
| YOLOv8s (fine-tune) | YOLO (đối chiếu) | 11.1 | 1280 | 23.9 | 41.9 | 19.8 / 29.1 | 21.9 / 25.9 (conf 0.4) |
| YOLO11s (fine-tune) | YOLO (đối chiếu) | 9.4 | 640 | 8.0 | 124.3 | 20.6 / 21.5 | 23.2 / 18.9 (conf 0.4) |
| YOLO11s (fine-tune) | YOLO (đối chiếu) | 9.4 | 1280 | 23.3 | 42.9 | 18.3 / 28.6 | 20.6 / 25.5 (conf 0.4) |
| YOLO26n (fine-tune) | YOLO (đối chiếu) | 2.5 | 640 | 10.1 | 99.3 | 24.9 / 20.2 | 24.9 / 20.2 (conf 0.35) |
| YOLO26n (fine-tune) | YOLO (đối chiếu) | 2.5 | 1280 | 11.9 | 84.1 | 21.7 / 24.4 | 24.6 / 21.4 (conf 0.4) |
| RT-DETR-l (fine-tune) | YOLO (đối chiếu) | 32.8 | 640 | 55.9 | 17.9 | 10.6 / 36.5 | 15.8 / 24.9 (conf 0.5) |
| RT-DETR-l (fine-tune) | YOLO (đối chiếu) | 32.8 | 1280 | 141.2 | 7.1 | 38.3 / 38.5 | 43.0 / 33.3 (conf 0.4) |
| Faster R-CNN MobileNetV3-FPN (fine-tune) | Hai bước | 19.4 | 640 | 19.4 | 51.5 | 50.4 / 39.7 | 55.4 / 29.1 (conf 0.5) |
| Faster R-CNN MobileNetV3-FPN (fine-tune) | Hai bước | 19.4 | 1280 | 33.9 | 29.5 | 25.9 / 41.1 | 31.3 / 31.4 (conf 0.5) |
