"""Tạo lưới ảnh để duyệt tay nhãn chuẩn của 100 khung đánh giá video (data_video_eval).

Mục duyệt:
  G = box nháp (yolo26x) lớp truck/bus, và box car/xe máy mà model trộn bất đồng
  P = box model trộn (imgsz 1280, conf 0.3) không khớp box nháp nào (có thể là xe bị sót)
Mỗi ô: ảnh cắt có lề, box vẽ đỏ, nhãn "id lớp-hiện-tại". Ghi ra data_video_eval/review/
  sheet_XX.jpg và items.json. Quyết định ghi vào review/decisions.txt rồi chạy 17_apply_gt.py.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / (sys.argv[sys.argv.index('--work') + 1] if '--work' in sys.argv else 'data_video_eval')
OUT = W / 'review'
NAMES = ['car', 'motorcycle', 'truck', 'bus']
SHORT = 'cmtb'
MIX = ROOT / 'runs/mix_4cls_yolo26s/weights/best.pt'
MIN_H = 12


def read(p, w, h):
    rows = []
    for l in p.read_text().split('\n'):
        if l.strip():
            c, cx, cy, bw, bh = map(float, l.split())
            rows.append([int(c), (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return rows


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def tile(img, box, text, size=220):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    s = max(bw, bh) * 1.6 + 20
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    X1, Y1 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    X2, Y2 = int(min(w, cx + s / 2)), int(min(h, cy + s / 2))
    crop = img[Y1:Y2, X1:X2].copy()
    cv2.rectangle(crop, (int(x1 - X1), int(y1 - Y1)), (int(x2 - X1), int(y2 - Y1)), (0, 0, 255), 2)
    k = size / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * k)), max(1, int(crop.shape[0] * k))))
    t = np.full((size + 26, size, 3), 40, np.uint8)
    t[26:26 + crop.shape[0], :crop.shape[1]] = crop
    cv2.putText(t, text, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return t


def main():
    OUT.mkdir(exist_ok=True)
    model = YOLO(str(MIX))
    items = []
    for p in sorted((W / 'images').glob('*.jpg')):
        img = cv2.imread(str(p)); h, w = img.shape[:2]
        gt = [g for g in read(W / 'labels_draft' / f'{p.stem}.txt', w, h) if g[4] - g[2] >= MIN_H]
        r = model.predict(img, imgsz=1280, conf=0.3, verbose=False)[0]
        pr = [[int(c)] + b for c, b in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist())]
        used = set()
        for gi, g in enumerate(gt):
            best, bj = 0, -1
            for j, q in enumerate(pr):
                v = iou(g[1:], q[1:])
                if v > best: best, bj = v, j
            thr = 0.3 if g[0] == 1 else 0.5
            agree = best >= thr and pr[bj][0] == g[0]
            if best >= thr: used.add(bj)
            if g[0] in (2, 3) or (not agree and not (g[0] == 1 and '--skip-gm' in sys.argv)):
                items.append({'img': p.stem, 'kind': 'G', 'cls': g[0], 'box': g[1:],
                              'model': pr[bj][0] if best >= thr else None})
        for j, q in enumerate(pr):
            if j in used or q[4] - q[2] < MIN_H: continue
            if max([iou(q[1:], g[1:]) for g in gt] + [0]) >= 0.3: continue
            items.append({'img': p.stem, 'kind': 'P', 'cls': q[0], 'box': q[1:], 'model': q[0]})
    # tách nhóm cho dễ duyệt: G xe lớn, G xe máy, P
    order = sorted(range(len(items)), key=lambda i: (items[i]['kind'], items[i]['cls'] == 1, items[i]['img']))
    items = [items[i] for i in order]
    for i, it in enumerate(items): it['id'] = i
    json.dump(items, open(OUT / 'items.json', 'w'), indent=0)
    cols, rows = 6, 4
    cache = {}
    for s in range(0, len(items), cols * rows):
        tiles = []
        for it in items[s:s + cols * rows]:
            img = cache.setdefault(it['img'], cv2.imread(str(W / 'images' / f"{it['img']}.jpg")))
            m = '' if it['model'] is None or it['model'] == it['cls'] else f">{SHORT[it['model']]}"
            tiles.append(tile(img, it['box'], f"{it['id']} {it['kind']}{SHORT[it['cls']]}{m}"))
        while len(tiles) < cols * rows: tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
        cv2.imwrite(str(OUT / f'sheet_{s // (cols * rows):03d}.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    from collections import Counter
    print(len(items), Counter((it['kind'], NAMES[it['cls']]) for it in items))


if __name__ == '__main__':
    main()
