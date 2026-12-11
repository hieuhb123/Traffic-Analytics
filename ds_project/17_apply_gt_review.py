"""Áp quyết định duyệt tay (data_video_eval/review/decisions.txt) lên nhãn nháp -> data_video_eval/labels_gt/.

G + c/m/t/b: đổi lớp | G + x: xóa (và xóa box xe máy nháp trùng vị trí đó (IoU>0.5) ở các khung
cùng video, vì đó là vật đứng yên bị gán nhầm lặp lại) | P + c/m/t/b: thêm box của model
(xe máy: bỏ qua nếu tâm nằm trong box xe máy nháp đã có, tránh trùng do box gồm cả người lái).
"""
import json, sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / (sys.argv[sys.argv.index('--work') + 1] if '--work' in sys.argv else 'data_video_eval')
R = W / 'review'
CODE = {'c': 0, 'm': 1, 't': 2, 'b': 3}
MIN_H = 12


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main():
    items = {it['id']: it for it in json.load(open(R / 'items.json'))}
    dec = {}
    for l in (R / 'decisions.txt').read_text().split('\n'):
        l = l.strip()
        if l and not l.startswith('#'):
            i, d = l.split(); dec[int(i)] = d
    out = W / 'labels_gt'; out.mkdir(exist_ok=True)
    labels, size = {}, {}
    for p in sorted((W / 'images').glob('*.jpg')):
        h, w = cv2.imread(str(p)).shape[:2]; size[p.stem] = (w, h)
        rows = []
        for l in (W / 'labels_draft' / f'{p.stem}.txt').read_text().split('\n'):
            if l.strip():
                c, cx, cy, bw, bh = map(float, l.split())
                rows.append([int(c), (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        labels[p.stem] = rows
    st = {'doi_lop': 0, 'xoa': 0, 'xoa_lan_truyen': 0, 'them': 0, 'bo_trung': 0}
    static = []
    for i, d in dec.items():
        it = items[i]; rows = labels[it['img']]
        if it['kind'] == 'G':
            k = max(range(len(rows)), key=lambda j: iou(rows[j][1:], it['box']) if rows[j][0] == it['cls'] else -1)
            if d == 'x':
                rows[k] = None; st['xoa'] += 1
                if it['cls'] == 1: static.append((it['img'].rsplit('_f', 1)[0], it['box']))
            else:
                rows[k][0] = CODE[d]; st['doi_lop'] += 1
    for img, rows in labels.items():
        for j, r in enumerate(rows):
            if r and r[0] == 1 and any(v == img.rsplit('_f', 1)[0] and iou(r[1:], b) > 0.5 for v, b in static):
                rows[j] = None; st['xoa_lan_truyen'] += 1
        labels[img] = [r for r in rows if r]
    for i, d in dec.items():
        it = items[i]
        if it['kind'] != 'P': continue
        rows = labels[it['img']]; b = it['box']
        if CODE[d] == 1:
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if any(r[0] == 1 and r[1] <= cx <= r[3] and r[2] <= cy <= r[4] for r in rows):
                st['bo_trung'] += 1; continue
        rows.append([CODE[d]] + b); st['them'] += 1
    for img, rows in labels.items():
        w, h = size[img]
        (out / f'{img}.txt').write_text(''.join(
            f'{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n'
            for c, x1, y1, x2, y2 in rows))
    from collections import Counter
    print(st, Counter(r[0] for rows in labels.values() for r in rows))


if __name__ == '__main__':
    main()
