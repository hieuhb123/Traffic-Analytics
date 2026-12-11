"""Bước 2: lọc khung ứng viên (21_scan_hn_frames.py), gán nhãn bằng yolo26x, chọn ~TARGET ảnh huấn luyện.

1. Bỏ camera dùng để đánh giá (data_video_eval: C140.15, C053.07; data_video_eval2: 23 cam) -> không rò rỉ.
2. Lọc khung: lỗi giải mã | màn xám > 2% ô | màn xanh lá > 1% ô | đứng hình (< 30 điểm đổi sau 2s)
   | quá tối (độ sáng TB < 35) | mờ: độ nét < 50% trung vị của cam đó hoặc < phân vị 5% toàn bộ
   | trùng: gần giống khung đã giữ của cùng cam (chênh ảnh thu nhỏ TB < DUP_DIFF).
3. yolo26x (imgsz 1280, conf 0.2, NMS theo lớp) -> gộp các box khác lớp trùng một xe (IoU >= 0.6),
   lấy lớp conf cao nhất rồi hạ lớp như lúc trộn dữ liệu: bus->truck nếu conf(truck) >= 0.5 conf(bus),
   truck->car nếu conf(car) >= 0.5 conf(truck). Giữ xe có conf >= 0.3.
   Xe máy: nới box gồm cả người lái (box 'person' đè lên xe) cho khớp kiểu nhãn VN.
4. Chọn ảnh: khung không có xe chỉ giữ ~10%; mỗi cam tối đa CAP ảnh; tổng TARGET, cam nhiều khung tốt lấy nhiều
   (chia kiểu đổ nước: nâng dần mức trần chung tới khi đủ TARGET). Trong cam ưu tiên khung có bus/truck.
5. Ghi <out>/images, labels, data.yaml, report.json và <out>/_check/: lưới mẫu khung bị loại theo từng lý do
   + 20 ảnh vẽ nhãn để kiểm bằng mắt.
Chạy: python ds_project/22_select_hn_train.py --cands C:/traffic_data/hn_cands --out C:/traffic_data/data_hn_cams
"""
import argparse, json, random, re, shutil
from collections import Counter, defaultdict
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['car', 'motorcycle', 'truck', 'bus']
COCO = {2: 0, 3: 1, 7: 2, 5: 3}
TARGET, CAP, EMPTY_KEEP, DUP_DIFF = 8000, 150, 0.10, 3.0
GRAY_MAX, GREEN_MAX, FROZEN_MIN, DARK_MIN = 0.02, 0.01, 30, 35
REL_SHARP, ABS_SHARP_PCT = 0.5, 5
KEEP_CONF, CLUSTER_IOU, DEMOTE = 0.3, 0.6, 0.5


def eval_codes():
    codes = {'C140.15', 'C053.07'}
    sel = ROOT / 'data_video_eval2/selection.json'
    if sel.exists():
        codes |= set(json.load(open(sel, encoding='utf-8')))
    return codes


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def teacher_labels(r):
    """r: kết quả yolo26x (classes 0,2,3,5,7). Trả về [(cls, x1,y1,x2,y2)]."""
    boxes = [(int(c), b, s) for c, b, s in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
    persons = [b for c, b, s in boxes if c == 0 and s >= 0.3]
    veh = sorted([(COCO[c], b, s) for c, b, s in boxes if c in COCO], key=lambda x: -x[2])
    used, out = set(), []
    for i, (c, b, s) in enumerate(veh):
        if i in used: continue
        conf = defaultdict(float); conf[c] = s
        for j in range(i + 1, len(veh)):
            if j not in used and iou(b, veh[j][1]) >= CLUSTER_IOU:
                used.add(j); conf[veh[j][0]] = max(conf[veh[j][0]], veh[j][2])
        if s < KEEP_CONF: continue
        if c == 3 and conf[2] >= DEMOTE * conf[3]: c = 2
        if c == 2 and conf[0] >= DEMOTE * conf[2]: c = 0
        b = list(b)
        if c == 1:                                   # gộp người lái vào box xe máy
            for p in persons:
                ix = max(0, min(p[2], b[2]) - max(p[0], b[0])); iy = max(0, min(p[3], b[3]) - max(p[1], b[1]))
                pcx = (p[0] + p[2]) / 2
                if ix * iy >= 0.2 * (p[2] - p[0]) * (p[3] - p[1]) and b[0] <= pcx <= b[2] and p[1] < b[1]:
                    b = [min(b[0], p[0]), min(b[1], p[1]), max(b[2], p[2]), max(b[3], p[3])]
        out.append((c, *b))
    return out


def sheet(paths_txt, dst, cols=6, w=320):
    tiles = []
    for p, txt in paths_txt:
        im = cv2.imread(str(p)); im = cv2.resize(im, (w, w * im.shape[0] // im.shape[1]))
        cv2.rectangle(im, (0, 0), (w, 18), (0, 0, 0), -1)
        cv2.putText(im, txt, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        tiles.append(im)
    if not tiles: return
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(dst), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cands', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--target', type=int, default=TARGET)
    a = ap.parse_args()
    rng = random.Random(0)
    C, OUT = Path(a.cands), Path(a.out)
    skip_codes = eval_codes()
    cams, rejected, st = {}, defaultdict(list), Counter()
    for d in sorted(p for p in C.iterdir() if (p / 'metrics.json').exists()):
        m = json.load(open(d / 'metrics.json', encoding='utf-8'))
        code = re.search(r'C\d{3}\.\d{2}', m['video'])
        if code and code.group() in skip_codes:
            st['cam_bo_vi_danh_gia'] += 1; continue
        cams[d.name] = (d, m)
    allsharp = [r['sharp'] for _, m in cams.values() for r in m['samples']]
    abs_floor = float(np.percentile(allsharp, ABS_SHARP_PCT)) if allsharp else 0
    good = {}
    for k, (d, m) in cams.items():
        med = float(np.median([r['sharp'] for r in m['samples']])) if m['samples'] else 0
        keep, last = [], None
        for r in m['samples']:
            p = d / f"{k}_f{r['idx']:05d}.jpg"
            why = ('loi_giai_ma' if r['corrupt'] else 'man_xam' if r['gray'] > GRAY_MAX else
                   'man_xanh' if r['green'] > GREEN_MAX else
                   'dung_hinh' if r['moved'] is not None and r['moved'] < FROZEN_MIN else
                   'qua_toi' if r['bright'] < DARK_MIN else
                   'mo' if r['sharp'] < max(REL_SHARP * med, abs_floor) else None)
            if why is None:
                th = cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), (160, 90)).astype(np.int16)
                if last is not None and np.abs(th - last).mean() < DUP_DIFF:
                    why = 'trung'
                else:
                    last = th
            if why:
                rejected[why].append((p, f"{k} {why} g{r['gray']*100:.0f} G{r['green']*100:.0f} s{r['sharp']:.0f} m{r['moved']}"))
                st[why] += 1
            else:
                keep.append(p)
        good[k] = keep
    print('loc:', dict(st), '| con lai', sum(map(len, good.values())), flush=True)

    teacher = YOLO(str(ROOT / 'yolo26x.pt'))
    labels, info = {}, {}
    for k, ps in good.items():
        for p in ps:
            r = teacher.predict(str(p), imgsz=1280, conf=0.2, classes=[0, 2, 3, 5, 7], verbose=False)[0]
            labels[p] = teacher_labels(r)
            n = Counter(x[0] for x in labels[p])
            info[p] = (n[2] + n[3], len(labels[p]))
        print(k, len(ps), 'khung', flush=True)
    # bỏ bớt khung không có xe
    for k in good:
        empty = [p for p in good[k] if info[p][1] == 0]
        drop = set(rng.sample(empty, int(len(empty) * (1 - EMPTY_KEEP))))
        st['khong_xe_bo'] += len(drop)
        good[k] = [p for p in good[k] if p not in drop]
    # chia quota kiểu đổ nước
    sizes = {k: len(v) for k, v in good.items()}
    cap = 0
    while cap < CAP and sum(min(n, cap + 1) for n in sizes.values()) <= a.target:
        cap += 1
    chosen = []
    for k, ps in good.items():
        q = min(len(ps), cap)
        pri = sorted(ps, key=lambda p: (-info[p][0], rng.random()))
        top = pri[:q // 3]                                       # 1/3 quota: khung nhiều bus/truck nhất
        rest = [p for p in ps if p not in set(top)]
        idx = np.linspace(0, len(rest) - 1, q - len(top)).round().astype(int) if q > len(top) and rest else []
        chosen += top + [rest[i] for i in sorted(set(idx))]
    print('tran moi cam', cap, '| chon', len(chosen), flush=True)

    for sub in ('images', 'labels', '_check'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    cls_n = Counter()
    for p in chosen:
        im = cv2.imread(str(p)); h, w = im.shape[:2]
        shutil.copy2(p, OUT / 'images' / p.name)
        lines = []
        for c, x1, y1, x2, y2 in labels[p]:
            cls_n[NAMES[c]] += 1
            lines.append(f'{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n')
        (OUT / 'labels' / f'{p.stem}.txt').write_text(''.join(lines))
    (OUT / 'data.yaml').write_text('path: ' + str(OUT).replace('\\', '/') + '\ntrain: images\nval: images\n'
                                   'names:\n  0: car\n  1: motorcycle\n  2: truck\n  3: bus\n')
    for why, items in rejected.items():
        sheet(rng.sample(items, min(36, len(items))), OUT / '_check' / f'loai_{why}.jpg')
    colors = [(0, 200, 0), (255, 160, 0), (0, 140, 255), (0, 0, 255)]
    picks = rng.sample(chosen, min(20, len(chosen)))
    for p in picks:
        im = cv2.imread(str(p))
        for c, x1, y1, x2, y2 in labels[p]:
            cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), colors[c], 2)
            cv2.putText(im, NAMES[c], (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[c], 2)
        cv2.imwrite(str(OUT / '_check' / f'nhan_{p.name}'), im)
    per_cam = Counter(p.parent.name for p in chosen)
    rep = {'loc': dict(st), 'tran_moi_cam': cap, 'so_anh': len(chosen), 'so_cam': len(per_cam),
           'so_nhan': dict(cls_n), 'anh_moi_cam': dict(per_cam), 'cam_bo_vi_danh_gia': sorted(skip_codes)}
    json.dump(rep, open(OUT / 'report.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k not in ('anh_moi_cam', 'cam_bo_vi_danh_gia')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
