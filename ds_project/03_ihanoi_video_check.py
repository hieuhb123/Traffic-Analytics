"""Kiểm tra mô hình trên video iHanoi (không có nhãn) - phần đánh giá trên dữ liệu thật.

Video iHanoi không có khung bao nên không tính được mAP. Script này:
  1. lấy mẫu 1 khung/giây từ video (đúng tần suất của pipeline),
  2. chạy 3 cấu hình: mô hình Roboflow (ngưỡng tối ưu trong threshold.json) ở ảnh 640 và 960,
     và mô hình COCO gốc chưa fine-tune (ngưỡng 0.25, chỉ giữ car/motorcycle/truck/bus),
  3. thống kê số xe phát hiện được mỗi khung theo lớp và so với phân bố của bộ huấn luyện,
  4. lưu khung hình mẫu có vẽ khung bao để kiểm tra bằng mắt.

Chạy từ thư mục gốc repo:
    python ds_project/03_ihanoi_video_check.py --video video_realtime/Sequence.mp4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ds_project" / "outputs"
WEIGHTS = ROOT / "runs/vehicle_v1_yolo26s/weights/best.pt"
NAMES = ["car", "motorcycle", "truck", "bus"]
COLORS = {0: (219, 111, 42), 1: (0, 123, 224), 2: (91, 158, 46), 3: (140, 58, 178)}


def draw(frame, boxes, title):
    img = frame.copy()
    for (x1, y1, x2, y2), c in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[c], 2)
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(ROOT / "video_realtime/Sequence.mp4"))
    ap.add_argument("--fps", type=float, default=1.0)
    a = ap.parse_args()

    conf = json.loads((OUT / "threshold.json").read_text())["best_conf"]
    model = YOLO(str(WEIGHTS))
    coco = YOLO("yolo26s.pt")
    coco_map = {2: 0, 3: 1, 7: 2, 5: 3}
    configs = [("roboflow_640", model, 640, conf, None), ("roboflow_960", model, 960, conf, None),
               ("coco_640", coco, 640, 0.25, coco_map)]
    cap = cv2.VideoCapture(a.video)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(int(round(vfps / a.fps)), 1)

    rows, samples = [], {}
    sample_idx = {int(n * k) // step * step for k in (0.3, 0.6)}
    for idx in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        for key, mdl, imgsz, cf, cmap in configs:
            r = mdl.predict(frame, conf=cf, imgsz=imgsz, verbose=False, device="cpu",
                            classes=list(cmap) if cmap else None)[0]
            cls = [cmap[c] if cmap else c for c in r.boxes.cls.int().tolist()]
            rows.append({"frame": idx, "t_sec": round(idx / vfps, 1), "config": key, "n_total": len(cls),
                         **{f"n_{nm}": cls.count(i) for i, nm in enumerate(NAMES)}})
            if idx in sample_idx:
                samples[(idx, key)] = (frame, list(zip(r.boxes.xyxy.int().tolist(), cls)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ihanoi_detections_per_frame.csv", index=False)

    train_share = json.loads((OUT / "eda_summary.json").read_text())["class_share_train_pct"]
    stats = {"video": Path(a.video).name, "resolution": f"{W}x{H}", "video_fps": vfps,
             "duration_sec": round(n / vfps, 1), "frames_sampled": int(df.frame.nunique()), "conf": conf}
    for key, g in df.groupby("config"):
        tot = g[[f"n_{c}" for c in NAMES]].sum()
        stats[key] = {
            "mean_vehicles_per_frame": round(float(g.n_total.mean()), 2),
            "median_vehicles_per_frame": float(g.n_total.median()),
            "frames_with_zero_detections_pct": round(float((g.n_total == 0).mean() * 100), 1),
            "class_share_pct": {c: round(float(tot[f'n_{c}'] / max(tot.sum(), 1) * 100), 1) for c in NAMES},
        }
    stats["train_class_share_pct"] = train_share
    (OUT / "ihanoi_video_check.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    # Khung mẫu: mô hình Roboflow bên trái, mô hình COCO gốc bên phải
    tiles = []
    label = {"roboflow_640": "Roboflow fine-tune", "coco_640": "COCO goc"}
    for idx in sorted(sample_idx):
        if (idx, "roboflow_640") not in samples:
            continue
        pair = [draw(samples[(idx, k)][0], samples[(idx, k)][1],
                     f"{label[k]}: {len(samples[(idx, k)][1])} xe (t = {idx / vfps:.0f}s)") for k in label]
        tiles.append(np.hstack(pair))
    if tiles:
        cv2.imwrite(str(OUT / "fig_ihanoi_samples.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])

    plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6, 3))
    for key, col, lab in (("coco_640", "#e07b00", "COCO gốc (conf 0.25)"),
                          ("roboflow_640", "#2a6fdb", f"Roboflow fine-tune (conf {conf:.2f})")):
        g = df[df.config == key]
        ax.plot(g.t_sec, g.n_total, color=col, lw=1.1, label=lab)
    ax.set_xlabel("Thời gian trong video (giây)"); ax.set_ylabel("Số xe phát hiện / khung")
    ax.legend(frameon=False); ax.set_title("Số xe phát hiện trên video iHanoi (1 khung/giây)")
    fig.tight_layout(); fig.savefig(OUT / "fig_ihanoi_counts.png"); plt.close(fig)


if __name__ == "__main__":
    main()
