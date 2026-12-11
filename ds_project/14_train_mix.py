"""Train yolo26s 4 lớp trên data_mix_4cls (VN x3 + BD + vehicledataset + tesi đã gán nhãn lại).
Khởi tạo từ model VN (runs/vehicle_v1_yolo26s/best.pt, cùng thứ tự lớp car, motorcycle, truck, bus).
Chọn checkpoint theo valid của VN.  Train xong tự đánh giá trên: VN test, val_bd, val_vehicleds, val_tesi
-> ds_project/outputs/mix_eval.json

Chạy: .venv/Scripts/python.exe ds_project/14_train_mix.py [--epochs 40] [--imgsz 640]
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'data_mix_4cls'


def evaluate(weights, name):
    m = YOLO(str(weights))
    res = {}
    for tag, yaml, split in [('VN test', D / 'data.yaml', 'test'), ('BD valid', D / 'data_val_bd.yaml', 'val'),
                             ('vehicleds valid', D / 'data_val_vehicleds.yaml', 'val'),
                             ('tesi valid', D / 'data_val_tesi.yaml', 'val')]:
        r = m.val(data=str(yaml), split=split, imgsz=640, batch=8, workers=0, verbose=False, plots=False,
                  project=str(ROOT / 'runs/cross_eval'), name=f'{name}_{tag.replace(" ", "_")}', exist_ok=True)
        res[tag] = {'P': round(float(r.box.mp), 4), 'R': round(float(r.box.mr), 4),
                    'mAP50': round(float(r.box.map50), 4), 'mAP5095': round(float(r.box.map), 4),
                    'per_class_mAP5095': {r.names[c]: round(float(r.box.maps[c]), 4) for c in r.box.ap_class_index}}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--name', default='mix_4cls_yolo26s')
    ap.add_argument('--eval-only', action='store_true')
    a = ap.parse_args()
    run = ROOT / 'runs' / a.name
    if not a.eval_only:
        YOLO(str(ROOT / 'runs/vehicle_v1_yolo26s/weights/best.pt')).train(
            data=str(D / 'data.yaml'), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, patience=10,
            workers=4, project=str(ROOT / 'runs'), name=a.name, exist_ok=True, close_mosaic=5,
            save_period=-1, plots=True)
    out = ROOT / 'ds_project/outputs/mix_eval.json'
    res = json.loads(out.read_text(encoding='utf-8')) if out.exists() else {}
    res[a.name] = evaluate(run / 'weights/best.pt', a.name)
    if 'vehicle_v1 (VN, truoc khi tron)' not in res:
        res['vehicle_v1 (VN, truoc khi tron)'] = evaluate(ROOT / 'runs/vehicle_v1_yolo26s/weights/best.pt', 'vehicle_v1')
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
