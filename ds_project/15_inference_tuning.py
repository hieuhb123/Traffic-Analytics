"""Thử tối ưu lúc chạy (không train lại) cho model mix_4cls trên 100 khung đánh giá
(cùng khung + nhãn nháp như 11_video_frame_eval.py):
  - imgsz 640 / 960 / 1280
  - ngưỡng conf riêng cho bus
  - cắt ô (tiling 2x2 có chồng lấn + ảnh gốc, gộp bằng NMS) cho xe nhỏ ở xa
  - bỏ phiếu lớp theo track: chạy tracker trên CẢ video, lớp của mỗi box = lớp xuất hiện nhiều nhất
    trong suốt track (offline, dùng cả khung sau) -> chấm tại các khung mẫu
Ra: ds_project/outputs/inference_tuning.{json,md}

Chạy: .venv/Scripts/python.exe ds_project/15_inference_tuning.py [--track-imgsz 960]
"""
import argparse
import importlib.util
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ev', ROOT / 'ds_project/11_video_frame_eval.py')
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

W = ROOT / 'runs/mix_4cls_yolo26s/weights/best.pt'
TOTAL = 'Tổng 2 video'


def frames_list():
    titles = list(ev.VIDEOS)
    return [(titles[int(p.name[1])], p) for p in sorted((ev.WORK / 'images').glob('*.jpg'))]


def filt(preds, bus_conf):
    return [p for p in preds if not (p[0] == 3 and p[5] < bus_conf)]


def predict_plain(model, img, imgsz):
    r = model.predict(img, imgsz=imgsz, conf=0.25, verbose=False)[0]
    return [(int(c), *b, s) for c, b, s in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]


def predict_tiled(model, img, imgsz=640, overlap=0.2):
    """Ảnh gốc + 4 ô (2x2, chồng 20%), gộp bằng NMS theo lớp."""
    h, w = img.shape[:2]
    tw, th = int(w / 2 * (1 + overlap)), int(h / 2 * (1 + overlap))
    boxes, scores, cls = [], [], []
    for (x0, y0, im) in [(0, 0, img)] + [(x, y, img[y:y + th, x:x + tw]) for x in (0, w - tw) for y in (0, h - th)]:
        r = model.predict(im, imgsz=imgsz, conf=0.25, verbose=False)[0]
        if len(r.boxes):
            b = r.boxes.xyxy.clone()
            b[:, [0, 2]] += x0; b[:, [1, 3]] += y0
            boxes.append(b); scores.append(r.boxes.conf); cls.append(r.boxes.cls)
    if not boxes:
        return []
    b, s, c = torch.cat(boxes), torch.cat(scores), torch.cat(cls)
    keep = batched_nms(b, s, c.long(), 0.5)
    return [(int(c[i]), *b[i].tolist(), float(s[i])) for i in keep.tolist()]


def score(frames, gt, preds_by_img, conf=0.35, bus_conf=0.35):
    per = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for title, p in frames:
        pr = [x[:5] for x in filt([x for x in preds_by_img[p] if x[5] >= conf], bus_conf)]
        ev.evaluate_frame(gt[p], pr, '4cls', per[TOTAL])
        ev.evaluate_frame(gt[p], pr, '4cls', per[ev.NEAR_KEY], min_h=ev.NEAR_H)
    out = {}
    for k, st in per.items():
        out[k] = {ev.GT_NAMES[c]: {'bo_sot_%': ev.pct(s['bo_sot'], s['gt']), 'nham_lop_%': ev.pct(s['nham_lop'], s['gt']),
                                   'bao_sai_%': ev.pct(s['bao_sai'] + s['nhan_sai_lop'], s['pred'])}
                  for c, s in sorted(st.items())}
    return out


def track_votes(model, imgsz, frames, base_preds):
    """Chạy tracker trên cả video, lớp của track = lớp có tổng conf lớn nhất suốt track (offline).
    Khung mẫu được tách bằng cách tua (seek) nên số khung lệch vài khung so với đọc tuần tự
    -> ghép khung mẫu với khung tuần tự giống nhất (ảnh thu nhỏ) trong cửa sổ +-150 khung.
    Box chấm điểm = box phát hiện thường (base_preds) tại khung mẫu; chỉ thay LỚP bằng lớp bỏ phiếu
    khi box đó trùng (IoU >= 0.5) một box của tracker ở khung tương ứng."""
    want = defaultdict(dict)
    for title, p in frames:
        want[title][int(p.stem.split('_f')[1])] = p
    thumb = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (80, 45)).astype(np.int16)
    out = {}
    for title, fn in ev.VIDEOS.items():
        model.predictor = None
        cap = cv2.VideoCapture(str(ev.REC / fn))
        last = max(want[title]) + 150
        hist, rows_at, th_at = defaultdict(Counter), {}, {}
        fi = 0
        while fi <= last:
            ok, img = cap.read()
            if not ok:
                break
            r = model.track(img, imgsz=imgsz, conf=0.25, persist=True, tracker='bytetrack.yaml', verbose=False)[0]
            ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [None] * len(r.boxes)
            rows = []
            for c, b, sc, t in zip(r.boxes.cls.int().tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), ids):
                if t is not None:
                    hist[t][c] += sc
                    rows.append((t, b))
            rows_at[fi] = rows
            th_at[fi] = thumb(img)
            fi += 1
        cap.release()
        offs = []
        for k, p in want[title].items():
            ref = thumb(cv2.imread(str(p)))
            cand = [j for j in range(k - 150, k + 151) if j in th_at]
            j = min(cand, key=lambda j: np.abs(th_at[j] - ref).mean())
            offs.append(j - k)
            vote = {}
            preds = []
            for c, *b, sc in base_preds[p]:
                best = max(rows_at[j], key=lambda tb: ev.iou(b, tb[1]), default=None)
                if best is not None and ev.iou(b, best[1]) >= 0.5:
                    c = hist[best[0]].most_common(1)[0][0]
                preds.append((c, *b, sc))
            out[p] = preds
        print(f'  track xong {title}: {fi} khung, lệch khung mẫu {min(offs)}..{max(offs)}', flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--track-imgsz', type=int, default=0, help='0 = dùng imgsz tốt nhất từ bước trước')
    a = ap.parse_args()
    frames = frames_list()
    gt, _ = ev.load_gt(frames)
    model = YOLO(str(W))
    res, preds, speed = {}, {}, {}

    for imgsz in (640, 960, 1280):
        t = time.time()
        preds[imgsz] = {p: predict_plain(model, str(p), imgsz) for _, p in frames}
        speed[imgsz] = round(1000 * (time.time() - t) / len(frames))
        res[f'imgsz {imgsz}'] = {'ms_per_frame': speed[imgsz], **score(frames, gt, preds[imgsz])}
        print(f'  xong imgsz {imgsz} ({speed[imgsz]} ms/khung)', flush=True)

    def miss_near(r):   # tiêu chí chọn: trung bình bỏ sót các lớp, chỉ xe gần
        return np.mean([v['bo_sot_%'] for v in r[ev.NEAR_KEY].values() if v['bo_sot_%'] is not None])
    best = min((640, 960, 1280), key=lambda s: miss_near(res[f'imgsz {s}']))

    for bc in (0.5, 0.6, 0.7):
        res[f'imgsz {best} + bus conf {bc}'] = {'ms_per_frame': speed[best], **score(frames, gt, preds[best], bus_conf=bc)}

    t = time.time()
    tiled = {p: predict_tiled(model, cv2.imread(str(p))) for _, p in frames}
    res['cắt ô 2x2 + ảnh gốc (640)'] = {'ms_per_frame': round(1000 * (time.time() - t) / len(frames)),
                                        **score(frames, gt, tiled)}
    print('  xong cắt ô', flush=True)

    ti = a.track_imgsz or best
    if ti not in preds:
        preds[ti] = {p: predict_plain(model, str(p), ti) for _, p in frames}
    tv = track_votes(model, ti, frames, preds[ti])
    res[f'imgsz {ti} + bỏ phiếu lớp theo track'] = {'ms_per_frame': None, **score(frames, gt, tv)}
    res[f'imgsz {ti} + bỏ phiếu lớp theo track + bus conf 0.6'] = {'ms_per_frame': None, **score(frames, gt, tv, bus_conf=0.6)}

    out = ROOT / 'ds_project/outputs/inference_tuning.json'
    out.write_text(json.dumps({'model': str(W.relative_to(ROOT)), 'best_imgsz': best, 'results': res},
                              ensure_ascii=False, indent=2), encoding='utf-8')

    cols = ['motorcycle', 'car', 'truck', 'bus']
    md = ['# Tối ưu lúc chạy cho model mix_4cls (100 khung, nhãn nháp)', '',
          'Mỗi ô: **bỏ sót % / nhầm lớp % / báo sai %**. conf 0.35 (bus theo cấu hình), IoU 0.5 (xe máy 0.3).', '']
    for key, title in ((TOTAL, 'Tất cả xe (cao ≥ 12px)'), (ev.NEAR_KEY, 'Chỉ xe gần (cao ≥ 48px)')):
        md += [f'## {title}', '', '| Cấu hình | ms/khung | ' + ' | '.join(ev.VN[c] for c in cols) + ' |',
               '|---|---|' + '---|' * len(cols)]
        for name, r in res.items():
            cells = []
            for c in cols:
                s = r[key].get(c)
                cells.append('' if s is None else ' / '.join('–' if s[k] is None else f'{s[k]:g}%'
                                                              for k in ('bo_sot_%', 'nham_lop_%', 'bao_sai_%')))
            md.append(f"| {name} | {r['ms_per_frame'] or '–'} | " + ' | '.join(cells) + ' |')
        md.append('')
    md.append('ms/khung đo trên RTX 3050 Laptop, gồm cả đọc ảnh. Bỏ phiếu theo track chạy trên cả video nên không ghi ms.')
    (ROOT / 'ds_project/outputs/inference_tuning.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
