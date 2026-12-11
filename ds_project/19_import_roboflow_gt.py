"""Nhập nhãn đã sửa tay trên Roboflow (export YOLO) vào <work>/labels_gt/.

- Ghép ảnh theo tên gốc (Roboflow đổi tên thành <gốc>_jpg.rf.<hash>.jpg).
- Đổi thứ tự lớp của Roboflow (theo data.yaml của export) sang thứ tự dự án: car, motorcycle, truck, bus.
- Kiểm tra kích thước ảnh khớp ảnh gốc; so sánh với nhãn nháp để báo số box đã sửa.
Chạy: python ds_project/19_import_roboflow_gt.py <thư mục export đã giải nén> --work data_video_eval2
"""
import re, sys
from collections import Counter
from pathlib import Path
import cv2, yaml

ROOT = Path(__file__).resolve().parents[1]
OURS = ['car', 'motorcycle', 'truck', 'bus']


def read(p):
    return [l.split() for l in p.read_text().split('\n') if l.strip()] if p.exists() else []


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    ix, iy = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-12)


def main():
    exp = Path(sys.argv[1])
    work = ROOT / (sys.argv[sys.argv.index('--work') + 1] if '--work' in sys.argv else 'data_video_eval2')
    names = yaml.safe_load(open(exp / 'data.yaml'))['names']
    names = list(names.values()) if isinstance(names, dict) else names
    remap = {i: OURS.index(n.lower()) for i, n in enumerate(names)}
    out = work / 'labels_gt'; out.mkdir(exist_ok=True)
    originals = {p.stem for p in (work / 'images').glob('*.jpg')}
    seen, st, cls_new, change = set(), Counter(), Counter(), Counter()
    for img in exp.rglob('images/*.jpg'):
        stem = re.sub(r'_jpg\.rf\.[0-9a-f]+$', '', img.stem)
        if stem not in originals:
            st['khong_khop_ten'] += 1; continue
        a, b = cv2.imread(str(img)).shape[:2], cv2.imread(str(work / 'images' / f'{stem}.jpg')).shape[:2]
        if a != b:
            st['sai_kich_thuoc'] += 1; continue
        rows = [[remap[int(r[0])]] + list(map(float, r[1:5])) for r in read(img.parent.parent / 'labels' / f'{img.stem}.txt')]
        draft = [[int(r[0])] + list(map(float, r[1:5])) for r in read(work / 'labels_draft' / f'{stem}.txt')]
        used = set()
        for r in rows:
            cls_new[OURS[r[0]]] += 1
            j = max(range(len(draft)), key=lambda k: iou(r[1:], draft[k][1:]) if k not in used else -1, default=None)
            if j is None or j in used or iou(r[1:], draft[j][1:]) < 0.5:
                change['them_hoac_ve_lai'] += 1; continue
            used.add(j)
            if draft[j][0] != r[0]: change[f'doi {OURS[draft[j][0]]}->{OURS[r[0]]}'] += 1
            elif iou(r[1:], draft[j][1:]) < 0.9: change['chinh_box'] += 1
            else: change['giu_nguyen'] += 1
        change['xoa'] += len(draft) - len(used)
        (out / f'{stem}.txt').write_text(''.join(f'{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n' for c, x, y, w, h in rows))
        seen.add(stem)
    print('anh nhap:', len(seen), '/', len(originals), dict(st))
    print('thieu:', sorted(originals - seen))
    print('so nhan moi:', dict(cls_new))
    print('so voi nhap:', dict(change))


if __name__ == '__main__':
    main()
