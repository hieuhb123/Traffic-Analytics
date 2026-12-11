"""Đánh giá các model trên bộ nhiều camera có nhãn sửa tay (data_video_eval2/labels_gt, từ Roboflow).

Cách chấm giống script 11/15 (IoU 0.5, xe máy 0.3; bỏ qua xe cao < 12px; conf 0.35):
  bỏ sót % / nhầm lớp % (trên số xe thật) | báo sai % (trên số box model, gồm cả box gán sai lớp)
Ra: ds_project/outputs/multicam_eval.{json,md} — tổng, xe gần (>= 48px), và từng camera (model trộn 1280).
"""
import importlib.util, json, sys
from collections import defaultdict
from pathlib import Path
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ev', ROOT / 'ds_project/11_video_frame_eval.py')
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
WORK = ROOT / 'data_video_eval2'
OUT = ROOT / 'ds_project/outputs'
MIX = 'runs/mix_4cls_yolo26s/weights/best.pt'
ID4 = {0: 0, 1: 1, 2: 2, 3: 3}
# tên, weights, imgsz, ánh xạ lớp, classes, bus_conf
CONFIGS = [
    ('roboflow VN (vehicle_v1) 640', 'runs/vehicle_v1_yolo26s/weights/best.pt', 640, ID4, None, 0.35),
    ('coco yolo26s 640', 'yolo26s.pt', 640, ev.COCO_TO_GT, list(ev.COCO_TO_GT), 0.35),
    ('model trộn 640', MIX, 640, ID4, None, 0.35),
    ('model trộn 1280', MIX, 1280, ID4, None, 0.35),
    ('model trộn 1280 + bus conf 0.6', MIX, 1280, ID4, None, 0.6),
    ('coco yolo26x 1280 (model thầy)', 'yolo26x.pt', 1280, ev.COCO_TO_GT, list(ev.COCO_TO_GT), 0.35),
]
NAMES = ev.GT_NAMES


def summarize(st):
    return {NAMES[c]: {'gt': s['gt'], 'bo_sot_%': ev.pct(s['bo_sot'], s['gt']), 'nham_lop_%': ev.pct(s['nham_lop'], s['gt']),
                       'bao_sai_%': ev.pct(s['bao_sai'] + s['nhan_sai_lop'], s['pred'])} for c, s in sorted(st.items())}


def main():
    # --extra "tên=weights" (lặp được): thêm model, chấm @640, @1280 và @1280 + bus 0.6; --out <tên file> (không đuôi)
    args, out_name = sys.argv[1:], 'multicam_eval'
    for i, x in enumerate(args):
        if x == '--extra':
            nm, w = args[i + 1].split('=', 1)
            CONFIGS.extend([(f'{nm} 640', w, 640, ID4, None, 0.35), (f'{nm} 1280', w, 1280, ID4, None, 0.35),
                            (f'{nm} 1280 + bus conf 0.6', w, 1280, ID4, None, 0.6)])
        if x == '--out':
            out_name = args[i + 1]
    imgs = sorted(p for p in (WORK / 'images').glob('*.jpg') if (WORK / 'labels_gt' / f'{p.stem}.txt').exists())
    gt = {}
    for p in imgs:
        h, w = cv2.imread(str(p)).shape[:2]
        gt[p] = ev.read_yolo(WORK / 'labels_gt' / f'{p.stem}.txt', w, h)
    cams = sorted({p.stem.rsplit('_f', 1)[0] for p in imgs})
    print(len(imgs), 'anh,', len(cams), 'camera')
    res, cache = {}, {}
    for name, w, sz, cmap, classes, bus_conf in CONFIGS:
        key = (w, sz)
        if key not in cache:
            m = YOLO(str(ROOT / w)); cache[key] = {}
            for p in imgs:
                r = m.predict(str(p), imgsz=sz, conf=0.25, classes=classes, verbose=False)[0]
                cache[key][p] = [(cmap[int(c)], *b, s) for c, b, s in
                                 zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist()) if int(c) in cmap]
        tot = defaultdict(lambda: defaultdict(int)); near = defaultdict(lambda: defaultdict(int))
        per_cam = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        for p in imgs:
            pr = [x[:5] for x in cache[key][p] if x[5] >= ev.CONF and not (x[0] == 3 and x[5] < bus_conf)]
            ev.evaluate_frame(gt[p], pr, '4cls', tot)
            ev.evaluate_frame(gt[p], pr, '4cls', near, min_h=ev.NEAR_H)
            ev.evaluate_frame(gt[p], pr, '4cls', per_cam[p.stem.rsplit('_f', 1)[0]])
        res[name] = {'tat_ca': summarize(tot), 'xe_gan': summarize(near),
                     'camera': {c: summarize(s) for c, s in per_cam.items()}}
        print(name, {k: (v['bo_sot_%'], v['nham_lop_%'], v['bao_sai_%']) for k, v in res[name]['tat_ca'].items()}, flush=True)
    json.dump({'so_anh': len(imgs), 'camera': cams, 'ket_qua': res}, open(OUT / f'{out_name}.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    vn = {'car': 'ô tô', 'motorcycle': 'xe máy', 'truck': 'xe tải', 'bus': 'xe buýt'}
    L = [f'# Đánh giá trên {len(imgs)} khung thật từ {len(cams)} camera (nhãn sửa tay trên Roboflow)', '',
         'Ô: bỏ sót % / nhầm lớp % / báo sai %. Ghép IoU 0.5 (xe máy 0.3), conf 0.35, bỏ qua xe cao < 12px.', '']
    for part, title in (('tat_ca', 'Tất cả xe'), ('xe_gan', 'Chỉ xe gần (box cao ≥ 48px)')):
        any_ = next(iter(res.values()))[part]
        L += [f'## {title}', '', '| Cấu hình | ' + ' | '.join(f"{vn[k]} (n={any_[k]['gt']})" for k in any_) + ' |',
              '|---' * (len(any_) + 1) + '|']
        for name, r in res.items():
            L.append(f'| {name} | ' + ' | '.join(f"{v['bo_sot_%']} / {v['nham_lop_%']} / {v['bao_sai_%']}" for v in r[part].values()) + ' |')
        L.append('')
    L += ['## Từng camera — model trộn 1280', '', '| Camera | ' + ' | '.join(vn[k] for k in NAMES) + ' |', '|---' * 5 + '|']
    for c, r in sorted(res['model trộn 1280']['camera'].items()):
        L.append(f'| {c.replace("_", ".")} | ' + ' | '.join(
            (f"{r[k]['bo_sot_%']} / {r[k]['nham_lop_%']} / {r[k]['bao_sai_%']} (n={r[k]['gt']})" if k in r else '–') for k in NAMES) + ' |')
    (OUT / f'{out_name}.md').write_text('\n'.join(L) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
