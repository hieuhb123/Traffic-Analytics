"""Bước 5-6 của quy trình: so sánh mô hình, tối ưu ngưỡng và đánh giá trên bộ Roboflow.

Chạy từ thư mục gốc repo (CPU chạy được, khoảng 5-10 phút):
    python ds_project/02_evaluate.py

So sánh 3 mô hình trên CÙNG một bộ đánh giá, cùng một cách tính:
    1. COCO zero-shot  : yolo26s.pt gốc (chưa fine-tune), đổi lớp COCO -> 4 lớp của dự án
    2. Bộ 534 ảnh      : runs/handoff_01_yolo26s/weights/best.pt (fine-tune trên bộ 534 ảnh)
    3. Roboflow (chính): runs/vehicle_v1_yolo26s/weights/best.pt

Đầu ra (ds_project/outputs/):
    eval_results.json    mAP / P / R / F1 theo mô hình, tập và lớp
    threshold.json       ngưỡng tin cậy tối ưu chọn trên validation
    fig_model_compare.png, fig_f1_vs_conf.png, fig_by_image_type.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "ds_project" / "outputs"
NAMES = ["car", "motorcycle", "truck", "bus"]           # thứ tự lớp của bộ Roboflow
IOUV = torch.linspace(0.5, 0.95, 10)

MODELS = {
    "COCO zero-shot": ("yolo26s.pt", {2: 0, 3: 1, 7: 2, 5: 3}),   # COCO car/motorcycle/truck/bus
    "Bộ 534 ảnh": (ROOT / "runs/handoff_01_yolo26s/weights/best.pt", {0: 0, 1: 1, 3: 2, 2: 3}),
    "Roboflow (chính)": (ROOT / "runs/vehicle_v1_yolo26s/weights/best.pt", {0: 0, 1: 1, 2: 2, 3: 3}),
}
SPLITS = {"val": "valid", "test": "test"}


def load_gt(split: str):
    folder = DATA / SPLITS[split]
    gts = {}
    for img in sorted((folder / "images").iterdir()):
        rows = [l.split() for l in (folder / "labels" / f"{img.stem}.txt").read_text().splitlines() if l.strip()]
        arr = np.array([[float(v) for v in r] for r in rows]) if rows else np.zeros((0, 5))
        gts[img] = arr
    return gts


def predict(model_path, cls_map, images):
    model = YOLO(str(model_path))
    preds = {}
    for i in range(0, len(images), 16):
        batch = images[i:i + 16]
        for img, r in zip(batch, model.predict([str(p) for p in batch], conf=0.001, iou=0.7,
                                               imgsz=640, max_det=300, verbose=False, device="cpu")):
            b = r.boxes
            keep = [j for j, c in enumerate(b.cls.int().tolist()) if c in cls_map]
            xyxy = b.xyxy[keep].cpu()
            conf = b.conf[keep].cpu()
            cls = torch.tensor([cls_map[c] for c in b.cls.int()[keep].tolist()], dtype=torch.float32)
            preds[img] = (xyxy, conf, cls, r.orig_shape)
    return preds


def match(pred_xyxy, pred_cls, gt_xyxy, gt_cls):
    """Ghép dự đoán với nhãn thật cho 10 ngưỡng IoU (giống DetectionValidator của Ultralytics)."""
    correct = np.zeros((len(pred_cls), len(IOUV)), dtype=bool)
    if len(gt_cls) == 0 or len(pred_cls) == 0:
        return correct
    iou = box_iou(gt_xyxy, pred_xyxy) * (gt_cls[:, None] == pred_cls[None, :])
    iou = iou.numpy()
    for k, t in enumerate(IOUV.tolist()):
        m = np.array(np.nonzero(iou >= t)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), k] = True
    return correct


def evaluate(preds, gts, subset=None):
    tp, conf, pcls, tcls = [], [], [], []
    for img, gt in gts.items():
        if subset is not None and img.name not in subset:
            continue
        xyxy, cf, cl, (h, w) = preds[img]
        g = torch.tensor(gt[:, 1:], dtype=torch.float32)
        gcls = torch.tensor(gt[:, 0], dtype=torch.float32)
        gxyxy = torch.stack([(g[:, 0] - g[:, 2] / 2) * w, (g[:, 1] - g[:, 3] / 2) * h,
                             (g[:, 0] + g[:, 2] / 2) * w, (g[:, 1] + g[:, 3] / 2) * h], 1) if len(g) else torch.zeros((0, 4))
        tp.append(match(xyxy, cl, gxyxy, gcls)); conf.append(cf.numpy()); pcls.append(cl.numpy()); tcls.append(gcls.numpy())
    tp, conf, pcls, tcls = map(np.concatenate, (tp, conf, pcls, tcls))
    res = ap_per_class(tp, conf, pcls, tcls, names={i: n for i, n in enumerate(NAMES)})
    # res: tp, fp, p, r, f1, ap, unique_classes, p_curve, r_curve, f1_curve, x, prec_values
    _, _, p, r, f1, ap, ucls, p_curve, r_curve, f1_curve, x, _ = res
    per_class = {NAMES[int(c)]: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                                 "mAP50": round(float(ap[i, 0]), 4), "mAP50-95": round(float(ap[i].mean()), 4)}
                 for i, c in enumerate(ucls)}
    summary = {"images": int(sum(1 for i in gts if subset is None or i.name in subset)),
               "instances": int(len(tcls)),
               "precision": round(float(p.mean()), 4), "recall": round(float(r.mean()), 4),
               "mAP50": round(float(ap[:, 0].mean()), 4), "mAP50-95": round(float(ap.mean()), 4),
               "per_class": per_class}
    curves = {"x": x, "f1": f1_curve.mean(0), "p": p_curve.mean(0), "r": r_curve.mean(0)}
    return summary, curves


def main():
    imgs = pd.read_csv(OUT / "images.csv")
    seen = set(imgs[(imgs.split == "test") & (imgs.seen_scene == True)].image)
    new = set(imgs[(imgs.split == "test") & (imgs.seen_scene == False)].image)
    t = imgs[imgs.split == "test"]
    cam = set(t[(t.img_w == 1920) & (t.img_h == 1080)].image)   # ảnh camera giao thông cố định
    other = set(t.image) - cam                                   # ảnh 605x806 / 605x605
    gts = {s: load_gt(s) for s in SPLITS}

    results, curves = {}, {}
    for name, (path, cmap) in MODELS.items():
        print("Đánh giá:", name)
        results[name], curves[name] = {}, {}
        for s in SPLITS:
            preds = predict(path, cmap, list(gts[s]))
            results[name][s], curves[name][s] = evaluate(preds, gts[s])
            if s == "test":
                results[name]["test_seen_scene"], _ = evaluate(preds, gts[s], seen)
                results[name]["test_new_scene"], _ = evaluate(preds, gts[s], new)
                results[name]["test_camera_1920x1080"], _ = evaluate(preds, gts[s], cam)
                results[name]["test_other_605px"], _ = evaluate(preds, gts[s], other)
        print(json.dumps({k: {m: v[m] for m in ("mAP50", "mAP50-95")} for k, v in results[name].items()}, ensure_ascii=False))

    # Tối ưu tham số: ngưỡng tin cậy cho F1 cao nhất, chọn trên VALIDATION rồi áp lên TEST
    main_name = "Roboflow (chính)"
    cv, ct = curves[main_name]["val"], curves[main_name]["test"]
    best_i = int(np.argmax(cv["f1"]))
    best_conf = float(cv["x"][best_i])
    def at(c, conf):
        i = int(np.argmin(np.abs(c["x"] - conf)))
        return {"precision": round(float(c["p"][i]), 4), "recall": round(float(c["r"][i]), 4), "f1": round(float(c["f1"][i]), 4)}
    threshold = {"chosen_on": "val", "best_conf": round(best_conf, 3),
                 "val_at_best": at(cv, best_conf), "test_at_best": at(ct, best_conf),
                 "test_at_0.35_script_default": at(ct, 0.35), "test_at_0.25_ultralytics_default": at(ct, 0.25)}
    print(json.dumps(threshold, indent=2))

    (OUT / "eval_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    (OUT / "threshold.json").write_text(json.dumps(threshold, indent=2))

    # ---------- Biểu đồ ----------
    plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    names = list(MODELS)
    fig, ax = plt.subplots(figsize=(6, 3))
    x = np.arange(len(names)); w = 0.36
    for k, (metric, col) in enumerate([("mAP50", "#2a6fdb"), ("mAP50-95", "#9dbdf0")]):
        vals = [results[n]["test"][metric] for n in names]
        bars = ax.bar(x + (k - .5) * w, vals, w, label=metric.replace("mAP50-95", "mAP@50–95").replace("mAP50", "mAP@50"), color=col)
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=1)
    ax.set_xticks(x, names); ax.set_ylim(0, 1); ax.set_ylabel("Điểm trên tập test (302 ảnh)")
    ax.legend(frameon=False, ncol=2, loc="upper left"); ax.set_title("So sánh mô hình với baseline")
    fig.tight_layout(); fig.savefig(OUT / "fig_model_compare.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(cv["x"], cv["f1"], label="Validation", color="#2a6fdb")
    ax.plot(ct["x"], ct["f1"], label="Test", color="#e07b00")
    ax.axvline(best_conf, color="#2a6fdb", ls="--", lw=1)
    ax.text(best_conf + .01, .1, f"ngưỡng tối ưu {best_conf:.2f}", color="#2a6fdb", fontsize=7)
    ax.axvline(0.35, color="gray", ls=":", lw=1); ax.text(0.36, .03, "0.35 (script cũ)", color="gray", fontsize=7)
    ax.set_xlabel("Ngưỡng tin cậy"); ax.set_ylabel("F1 trung bình 4 lớp"); ax.set_ylim(0, 1)
    ax.legend(frameon=False); ax.set_title("Chọn ngưỡng tin cậy theo F1")
    fig.tight_layout(); fig.savefig(OUT / "fig_f1_vs_conf.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3))
    r = results[main_name]
    cats = ["test_camera_1920x1080", "test_other_605px"]
    labels = [f"Camera giao thông 1920×1080\n({r[cats[0]]['images']} ảnh)",
              f"Ảnh 605×806 và 605×605\n({r[cats[1]]['images']} ảnh)"]
    for k, (metric, col) in enumerate([("mAP50", "#2a6fdb"), ("mAP50-95", "#9dbdf0")]):
        vals = [r[c][metric] for c in cats]
        bars = ax.bar(np.arange(2) + (k - .5) * .36, vals, .36, color=col,
                      label=metric.replace("mAP50-95", "mAP@50–95").replace("mAP50", "mAP@50"))
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=1)
    ax.set_xticks(np.arange(2), labels); ax.set_ylim(0, 1.05); ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_title("Mô hình Roboflow trên tập test, theo loại ảnh")
    fig.tight_layout(); fig.savefig(OUT / "fig_by_image_type.png"); plt.close(fig)


if __name__ == "__main__":
    main()
