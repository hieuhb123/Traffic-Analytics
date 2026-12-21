"""Khoảng tin cậy 95% cho chênh lệch tỉ lệ bỏ sót / báo sai giữa các mô hình fine-tune (bootstrap theo camera).

Lấy mẫu lại 23 camera có hoàn lại 5000 lần; mỗi lần tính tỉ lệ gộp của từng mô hình rồi lấy hiệu so với YOLO26s.
Ra: ds_project/outputs/arch_bootstrap.json
"""
import importlib.util, json
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ev', ROOT / 'ds_project/11_video_frame_eval.py')
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
WORK = ROOT / 'data_video_eval2'
MODELS = {'YOLO26s': 'yolo26s', 'YOLO11s': 'yolo11s', 'YOLOv8s': 'yolov8s', 'YOLO26n': 'yolo26n', 'YOLO26m': 'yolo26m'}
REF = 'YOLO26s'


def main():
    imgs = sorted(p for p in (WORK / 'images').glob('*.jpg') if (WORK / 'labels_gt' / f'{p.stem}.txt').exists())
    gt = {}
    for p in imgs:
        h, w = cv2.imread(str(p)).shape[:2]
        gt[p] = ev.read_yolo(WORK / 'labels_gt' / f'{p.stem}.txt', w, h)
    cams = sorted({p.stem.rsplit('_f', 1)[0] for p in imgs})
    counts = {}  # (model, sz) -> mảng [camera, (bo_sot, gt, bao_sai, pred)]
    for name, stem in MODELS.items():
        b = ROOT / f'runs/arch_{stem}/weights/best.pt'
        if not (b.exists() and (b.parents[1] / 'done.txt').exists()):
            continue
        m = YOLO(str(b))
        for sz in (640, 1280):
            per = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
            for p in imgs:
                r = m.predict(str(p), imgsz=sz, conf=0.25, verbose=False)[0]
                pr = [(int(c), *bx) for c, bx, s in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist())
                      if s >= ev.CONF]
                ev.evaluate_frame(gt[p], pr, '4cls', per[p.stem.rsplit('_f', 1)[0]])
            counts[(name, sz)] = np.array([[sum(s[k] for s in per[c].values()) if k != 'bs' else
                                            sum(s['bao_sai'] + s['nhan_sai_lop'] for s in per[c].values())
                                            for k in ('bo_sot', 'gt', 'bs', 'pred')] for c in cams], float)
            print(name, sz, 'xong', flush=True)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(cams), size=(5000, len(cams)))
    out = {}
    for sz in (640, 1280):
        ref = counts[(REF, sz)][idx].sum(1)
        for name in MODELS:
            if name == REF or (name, sz) not in counts:
                continue
            o = counts[(name, sz)][idx].sum(1)
            d_miss = 100 * (o[:, 0] / o[:, 1] - ref[:, 0] / ref[:, 1])
            d_fp = 100 * (o[:, 2] / o[:, 3] - ref[:, 2] / ref[:, 3])
            out[f'{name} - {REF} @{sz}'] = {
                'bo_sot_diem': [round(float(np.percentile(d_miss, q)), 1) for q in (2.5, 50, 97.5)],
                'bao_sai_diem': [round(float(np.percentile(d_fp, q)), 1) for q in (2.5, 50, 97.5)]}
            print(f'{name} - {REF} @{sz}', out[f'{name} - {REF} @{sz}'])
    json.dump(out, open(ROOT / 'ds_project/outputs/arch_bootstrap.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
