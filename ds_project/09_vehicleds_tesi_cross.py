"""Cross-dataset experiment: vehicledataset (Malaysia CCTV) vs tesi (Montreal CCTV), 1 class 'vehicle'.
1) train YOLO26s on each dataset (same settings as the other project runs, 30 epochs)
2) evaluate both models + COCO yolo26s (car/bus/truck -> vehicle) on
   vehicledataset valid (no test split exists) and tesi test.
Results -> ds_project/outputs/vehicleds_tesi_cross_eval.json

Usage: python ds_project/09_vehicleds_tesi_cross.py <project root> [--skip-train]
"""
import json
import os
import sys

from ultralytics import YOLO

ROOT = sys.argv[1]
SETS = {
    'vehicleds valid': (f'{ROOT}/data_vehicleds_1cls/data.yaml', 'val'),
    'tesi test': (f'{ROOT}/data_tesi_1cls/data.yaml', 'test'),
}
RUNS = {'vehicleds': 'data_vehicleds_1cls', 'tesi': 'data_tesi_1cls'}
COCO_VEHICLE = [2, 5, 7]  # car, bus, truck


def summarize(r):
    return dict(P=round(float(r.box.mp), 4), R=round(float(r.box.mr), 4),
                mAP50=round(float(r.box.map50), 4), mAP5095=round(float(r.box.map), 4))


def coco_yaml(data_yaml, split, names):
    """Mirror a split with all labels as COCO 'car' (2); single_cls collapses classes at eval."""
    src = os.path.dirname(data_yaml) + ('/valid' if split == 'val' else f'/{split}')
    dst = f'{ROOT}/runs/cross_eval/_coco_sets/{os.path.basename(os.path.dirname(data_yaml))}_{split}'
    os.makedirs(f'{dst}/images', exist_ok=True)
    os.makedirs(f'{dst}/labels', exist_ok=True)
    for fn in os.listdir(f'{src}/images'):
        if not os.path.exists(f'{dst}/images/{fn}'):
            os.link(f'{src}/images/{fn}', f'{dst}/images/{fn}')
        stem = os.path.splitext(fn)[0]
        rows = [l.split() for l in open(f'{src}/labels/{stem}.txt')]
        with open(f'{dst}/labels/{stem}.txt', 'w') as f:
            f.write(''.join(' '.join(['2'] + r[1:]) + '\n' for r in rows if len(r) == 5))
    with open(f'{dst}/data.yaml', 'w') as f:
        f.write(f'path: {dst}\ntrain: images\nval: images\nnames:\n' + ''.join(f'  {k}: {v}\n' for k, v in names.items()))
    return f'{dst}/data.yaml'


if __name__ == '__main__':
    if '--skip-train' not in sys.argv:
        import torch
        for name, d in RUNS.items():
            last = f'{ROOT}/runs/{name}_1cls_yolo26s/weights/last.pt'
            if os.path.exists(last):
                # Ultralytics strips the optimizer from last.pt only when training has finished.
                if torch.load(last, map_location='cpu', weights_only=False).get('optimizer') is None:
                    continue  # finished
                YOLO(last).train(resume=True)  # interrupted -> continue from the last saved epoch
                continue
            YOLO(f'{ROOT}/yolo26s.pt').train(data=f'{ROOT}/{d}/data.yaml', epochs=30, patience=10, batch=8,
                                              imgsz=640, workers=4, save_period=10, project=f'{ROOT}/runs',
                                              name=f'{name}_1cls_yolo26s', exist_ok=True)
    kw = dict(imgsz=640, batch=8, workers=2, verbose=False, plots=False, project=f'{ROOT}/runs/cross_eval', exist_ok=True)
    out = {}
    for mn in RUNS:
        m = YOLO(f'{ROOT}/runs/{mn}_1cls_yolo26s/weights/best.pt')
        for sn, (d, sp) in SETS.items():
            out[f'{mn} | {sn}'] = summarize(m.val(data=d, split=sp, name=f'{mn}_{sn}'.replace(' ', '_'), **kw))
            print(mn, '|', sn, out[f'{mn} | {sn}'], flush=True)
    cm = YOLO(f'{ROOT}/yolo26s.pt')
    for sn, (d, sp) in SETS.items():
        y = coco_yaml(d, sp, cm.names)
        out[f'coco yolo26s | {sn}'] = summarize(cm.val(data=y, split='val', classes=COCO_VEHICLE, single_cls=True,
                                                       name=f'coco_{sn}'.replace(' ', '_'), **kw))
        print('coco |', sn, out[f'coco yolo26s | {sn}'], flush=True)
    json.dump(out, open(f'{ROOT}/ds_project/outputs/vehicleds_tesi_cross_eval.json', 'w'), indent=2)
    print('DONE', flush=True)
