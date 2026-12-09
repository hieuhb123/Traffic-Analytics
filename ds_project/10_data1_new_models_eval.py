"""Evaluate the cross-dataset models on data_1 val+test (160 internet images).
data_1 order is 0 car, 1 motorcycle, 2 bus, 3 truck; GT is remapped per model's label space:
  4cls (project order car, motorcycle, truck, bus) | 2cls (motorcycle, vehicle) | 1cls (vehicle)
Results are merged into ds_project/outputs/data1_eval_results.json under each model name.

Usage: python ds_project/10_data1_new_models_eval.py
"""
import json
import os
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'data_1'
SPACES = {
    '4cls': ({0: 0, 1: 1, 2: 3, 3: 2}, ['car', 'motorcycle', 'truck', 'bus']),
    '2cls': ({0: 1, 1: 0, 2: 1, 3: 1}, ['motorcycle', 'vehicle']),
    '1cls': ({0: 0, 2: 0, 3: 0}, ['vehicle']),
}
MODELS = {
    'BD (roadvehicle)': ('runs/roadvehicle_4cls_yolo26s/weights/best.pt', '4cls'),
    'KITTI': ('runs/kitti_4cls_yolo26s/weights/best.pt', '4cls'),
    'vehicledataset 2 lớp': ('runs/vehicleds_2cls_yolo26s/weights/best.pt', '2cls'),
    'vehicledataset 1 lớp': ('runs/vehicleds_1cls_yolo26s/weights/best.pt', '1cls'),
    'tesi': ('runs/tesi_1cls_yolo26s/weights/best.pt', '1cls'),
}


def build(space):
    m, names = SPACES[space]
    dst = ROOT / f'data_1_eval_{space}'
    (dst / 'images').mkdir(parents=True, exist_ok=True)
    (dst / 'labels').mkdir(parents=True, exist_ok=True)
    for split in ('val', 'test'):
        for img in (SRC / 'images' / split).iterdir():
            out = dst / 'images' / img.name
            if not out.exists():
                os.link(img, out)
            lp = SRC / 'labels' / split / (img.stem + '.txt')
            rows = [l.split() for l in lp.read_text().splitlines() if l.strip()] if lp.exists() else []
            (dst / 'labels' / (img.stem + '.txt')).write_text(
                ''.join(' '.join([str(m[int(r[0])])] + r[1:5]) + '\n' for r in rows if int(r[0]) in m))
    y = dst / 'data.yaml'
    y.write_text(f'path: {dst.as_posix()}\ntrain: images\nval: images\nnames:\n' + ''.join(f'- {n}\n' for n in names))
    return y


if __name__ == '__main__':
    outp = ROOT / 'ds_project/outputs/data1_eval_results.json'
    res = json.loads(outp.read_text(encoding='utf-8'))
    yamls = {s: build(s) for s in SPACES}
    for name, (w, space) in MODELS.items():
        r = YOLO(str(ROOT / w)).val(data=str(yamls[space]), split='val', imgsz=640, batch=8, workers=0,
                                    verbose=False, plots=False, project=str(ROOT / 'runs/cross_eval'),
                                    name=f'data1_{space}_{Path(w).parts[1]}', exist_ok=True)
        per = {r.names[c]: {'mAP50': round(float(r.box.all_ap[i][0]), 4), 'mAP50-95': round(float(r.box.maps[c]), 4)}
               for i, c in enumerate(r.box.ap_class_index)}
        res[name] = {'val+test': {'images': 160, 'label_space': space, 'precision': round(float(r.box.mp), 4),
                                  'recall': round(float(r.box.mr), 4), 'mAP50': round(float(r.box.map50), 4),
                                  'mAP50-95': round(float(r.box.map), 4), 'per_class': per}}
        print(name, '|', space, '| mAP50', res[name]['val+test']['mAP50'], '| mAP50-95', res[name]['val+test']['mAP50-95'], '|', per, flush=True)
    outp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
