"""Vẽ ảnh kiểm tra nhãn của data_mix_4cls (chỉ ảnh vehicledataset / tesi có box gán lại).
Màu theo lớp; nhãn chữ:  car = nhãn gốc,  car* = lớp do model thầy chọn,
car? = không khớp thầy -> mặc định car,  motorcycle+ = xe máy bổ sung cho tesi.
Ra: data_mix_4cls/_check/*.jpg  và  ds_project/outputs/fig_mix_label_check.jpg (lưới thu nhỏ)

Chạy: .venv/Scripts/python.exe ds_project/13_vis_mix_check.py [--n 20] [--seed 1]
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / 'data_mix_4cls'
NAMES = ['car', 'motorcycle', 'truck', 'bus']
COL = {0: (0, 220, 0), 1: (0, 200, 255), 2: (255, 0, 255), 3: (255, 128, 0)}
MARK = {'goc': '', 'thay': '*', 'mac_dinh_car': '?', 'them_xe_may': '+'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    prov = json.loads((DST / 'provenance.json').read_text(encoding='utf-8'))
    rng = random.Random(a.seed)
    keys = sorted(k for k in prov if k.startswith('train/') and any(h != 'goc' for h in prov[k]))
    half = a.n // 2
    pick = rng.sample([k for k in keys if '/vehicleds__' in k], half) + \
        rng.sample([k for k in keys if '/tesi__' in k], a.n - half)
    out_dir = DST / '_check'
    out_dir.mkdir(exist_ok=True)
    thumbs = []
    for i, k in enumerate(pick):
        split, fn = k.split('/', 1)
        im = cv2.imread(str(DST / split / 'images' / fn))
        h, w = im.shape[:2]
        s = max(1.0, 960 / max(h, w))
        im = cv2.resize(im, (int(w * s), int(h * s)))
        h, w = im.shape[:2]
        rows = [l.split() for l in (DST / split / 'labels' / (Path(fn).stem + '.txt')).read_text().splitlines()]
        for r, how in zip(rows, prov[k]):
            c = int(r[0]); cx, cy, bw, bh = map(float, r[1:])
            p1 = (int((cx - bw / 2) * w), int((cy - bh / 2) * h)); p2 = (int((cx + bw / 2) * w), int((cy + bh / 2) * h))
            cv2.rectangle(im, p1, p2, COL[c], 1 if how == 'goc' else 2)
            cv2.putText(im, NAMES[c][:4] + MARK[how], (p1[0], max(10, p1[1] - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, COL[c], 1, cv2.LINE_AA)
        cv2.putText(im, f'#{i} {fn[:40]}', (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        cv2.imwrite(str(out_dir / f'{i:02d}.jpg'), im)
        thumbs.append(cv2.resize(im, (480, int(480 * h / w)))[:360].copy() if h * 480 / w >= 360
                      else cv2.copyMakeBorder(cv2.resize(im, (480, int(480 * h / w))), 0, 360 - int(480 * h / w), 0, 0,
                                              cv2.BORDER_CONSTANT))
    grid = np.vstack([np.hstack(thumbs[r:r + 4]) for r in range(0, len(thumbs), 4)])
    cv2.imwrite(str(ROOT / 'ds_project/outputs/fig_mix_label_check.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f'{len(pick)} ảnh -> {out_dir}')


if __name__ == '__main__':
    main()
