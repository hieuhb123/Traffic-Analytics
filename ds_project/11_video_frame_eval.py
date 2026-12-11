"""Đánh giá định lượng trên khung hình video camera thật (bổ sung cho video_qualitative_eval).

Quy trình:
  1. Lấy N khung hình cách đều từ mỗi video  -> data_video_eval/images/
  2. Nhãn chuẩn (GT):
       - nếu có data_video_eval/labels_gt/<ảnh>.txt (nhãn đã sửa tay, YOLO 4 lớp
         car, motorcycle, truck, bus) thì dùng nhãn đó;
       - nếu không, tạo nhãn NHÁP bằng yolo26x COCO (imgsz 1280) -> data_video_eval/labels_draft/
     => kết quả trên nhãn nháp chỉ là ước lượng, cần sửa tay labels để có số liệu chính thức.
  3. Chạy từng model (conf 0.35, như lúc xem video), ghép box với GT theo IoU >= 0.5, đếm:
       đúng (TP) | nhầm lớp | bỏ sót | báo sai (box không ứng với xe nào)
     theo từng lớp trong không gian nhãn của model:
       4 lớp: car, motorcycle, truck, bus | 2 lớp: motorcycle, vehicle | 1 lớp: vehicle
     (vehicle = car + truck + bus). Lớp GT mà model không có (vd xe máy với tesi) được coi
     là vùng bỏ qua: box của model trùng vào đó không tính đúng cũng không tính sai.
     GT cao < MIN_H px (xe quá xa) cũng bỏ qua.
  4. Ghi ds_project/outputs/video_frame_eval.{json,csv,md}. KHÔNG sửa video_qualitative_eval.*

Chạy: .venv/Scripts/python.exe ds_project/11_video_frame_eval.py [--n 50]
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / 'colectdata/xem_camera/recordings'
# Bản quay 10 phút mới nhất của mỗi cam (bản 08:46/08:56 bị vỡ hình do quay 10-19 cam cùng lúc,
# bản quay lại chỉ 2 cam cùng lúc thì sạch, ~15 fps).
CAMS = {
    'Minh Khai - Tam Trinh (C140.15-PTZ)': 'C140.15',
    'CATP_Phan Đình Phùng - Cửa Bắc (C053.07-OD)': 'C053.07',
}
VIDEOS = {t: max(REC.glob(f'*{code}*.mp4'), key=lambda p: p.stat().st_mtime).name for t, code in CAMS.items()}
WORK = ROOT / 'data_video_eval'
OUT = ROOT / 'ds_project/outputs'
GT_NAMES = ['car', 'motorcycle', 'truck', 'bus']            # không gian nhãn GT (4 lớp dự án)
COCO_TO_GT = {2: 0, 3: 1, 7: 2, 5: 3}                     # car, motorcycle, truck, bus
IOU, CONF, MIN_H = 0.5, 0.35, 12
# Xe máy: model train trên dữ liệu VN vẽ box bao cả người lái, nhãn COCO chỉ bao phần xe
# -> hai box lệch nhau (IoU thường 0.3-0.5) dù cùng một xe. Hạ ngưỡng ghép riêng cho xe máy.
IOU_MOTO = 0.3
NEAR_H = 48          # bảng phụ: chỉ tính xe gần (box cao >= 48px), xe nhỏ hơn coi là vùng bỏ qua
NEAR_KEY = 'Tổng 2 video — chỉ xe gần (box cao ≥ 48px)'

# không gian nhãn: GT class -> class của không gian (None = bỏ qua)
SPACES = {
    '4cls': ({0: 0, 1: 1, 2: 2, 3: 3}, ['car', 'motorcycle', 'truck', 'bus']),
    '2cls': ({0: 1, 1: 0, 2: 1, 3: 1}, ['motorcycle', 'vehicle']),
    '1cls': ({0: 0, 1: None, 2: 0, 3: 0}, ['vehicle']),
}
# tên, weights, không gian, ánh xạ class model -> class không gian, classes lọc khi predict
MODELS = [
    ('vehicledataset', 'runs/vehicleds_2cls_yolo26s/weights/best.pt', '2cls', {0: 0, 1: 1}, None),
    ('tesi', 'runs/tesi_1cls_yolo26s/weights/best.pt', '1cls', {0: 0}, None),
    ('roboflow', 'runs/vehicle_v1_yolo26s/weights/best.pt', '4cls', {0: 0, 1: 1, 2: 2, 3: 3}, None),
    ('bd', 'runs/roadvehicle_4cls_yolo26s/weights/best.pt', '4cls', {0: 0, 1: 1, 2: 2, 3: 3}, None),
    ('coco yolo26s', 'yolo26s.pt', '4cls', COCO_TO_GT, list(COCO_TO_GT)),
    ('mix (VN+BD+vehicleds+tesi)', 'runs/mix_4cls_yolo26s/weights/best.pt', '4cls', {0: 0, 1: 1, 2: 2, 3: 3}, None),
]
VN = {'car': 'ô tô', 'motorcycle': 'xe máy', 'truck': 'truck', 'bus': 'bus', 'vehicle': 'vehicle'}


def frame_quality(path):
    """Đọc hết video, trả về mảng bool 'khung hỏng' theo chỉ số khung:
       - xám (luồng mất dữ liệu, trình giải mã tô xám trung tính ~128): > 2% ô 10x10 (ảnh thu 160x90)
         có màu trung tính ~128 và gần như phẳng (độ lệch chuẩn < 2) -- mặt đường thật vẫn có vân/màu
       - đứng hình (luồng treo): không đổi so với khung cách đó 2 giây"""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    small, gray = [], []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        c = cv2.resize(im, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        b = c.reshape(9, 10, 16, 10, 3).transpose(0, 2, 1, 3, 4).reshape(9, 16, 100, 3)
        gray.append(((np.abs(b.mean(2) - 128).max(-1) < 8) & (b.std(2).max(-1) < 2.0)).mean() > 0.02)
        small.append(cv2.cvtColor(c.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.int16))
    cap.release()
    s = np.stack(small)
    gray = np.array(gray)
    lag = int(2 * fps)
    still = np.zeros(len(s), bool)
    diff = np.abs(s[lag:] - s[:-lag]).mean(axis=(1, 2)) < 0.2
    still[lag:] |= diff
    still[:-lag] |= diff
    return gray | still


def extract_frames(n, n_cand):
    """Lấy n_cand khung ứng viên cách đều trong các đoạn KHÔNG hỏng, bỏ khung trong
    data_video_eval/exclude.txt (khung nhòe/vỡ hình loại bằng mắt), rồi giữ n khung cách đều."""
    (WORK / 'images').mkdir(parents=True, exist_ok=True)
    (WORK / 'candidates').mkdir(parents=True, exist_ok=True)
    excl_file = WORK / 'exclude.txt'
    excluded = set(excl_file.read_text().split()) if excl_file.exists() else set()
    frames, report = [], {}
    for vi, (title, fn) in enumerate(VIDEOS.items()):
        bad = frame_quality(REC / fn)
        good = np.flatnonzero(~bad)
        cand = good[np.linspace(0, len(good) - 1, n_cand + 2, dtype=int)[1:-1]]
        cap = cv2.VideoCapture(str(REC / fn))
        kept = []
        for fi in cand:
            key = f'v{vi}_f{fi:05d}'
            p = WORK / 'candidates' / f'{key}.jpg'
            if not p.exists():
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                ok, img = cap.read()
                if not ok:
                    continue
                cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if key not in excluded:
                kept.append(p)
        cap.release()
        sel = [kept[i] for i in np.linspace(0, len(kept) - 1, min(n, len(kept)), dtype=int)]
        for p in sel:
            dst = WORK / 'images' / p.name
            if not dst.exists():
                dst.write_bytes(p.read_bytes())
            frames.append((title, dst))
        report[title] = {'video': fn, 'frames_total': int(len(bad)), 'frames_bad_auto': int(bad.sum()),
                         'candidates': len(cand), 'excluded_manual': len(cand) - len(kept), 'used': len(sel)}
        print(f'  {title}: {len(bad)} khung, hỏng tự động {bad.sum()} ({100 * bad.mean():.0f}%), '
              f'ứng viên {len(cand)}, loại tay {len(cand) - len(kept)}, dùng {len(sel)}')
    return frames, report


def read_yolo(p, w, h):
    rows = []
    for line in p.read_text().splitlines():
        if line.strip():
            c, cx, cy, bw, bh = map(float, line.split()[:5])
            rows.append((int(c), (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return rows


def load_gt(frames):
    """Trả về {ảnh: [(cls, x1, y1, x2, y2)]} và nguồn nhãn ('tay' / 'nháp')."""
    hand, draft = WORK / 'labels_gt', WORK / 'labels_draft'
    draft.mkdir(exist_ok=True)
    big = None
    gt, src = {}, {}
    for _, p in frames:
        h, w = cv2.imread(str(p)).shape[:2]
        if (hand / f'{p.stem}.txt').exists():
            gt[p], src[p] = read_yolo(hand / f'{p.stem}.txt', w, h), 'tay'
            continue
        dp = draft / f'{p.stem}.txt'
        if not dp.exists():
            big = big or YOLO(str(ROOT / 'yolo26x.pt'))
            r = big.predict(str(p), imgsz=1280, conf=0.3, classes=list(COCO_TO_GT), verbose=False)[0]
            lines = [f'{COCO_TO_GT[int(c)]} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}\n'
                     for c, (x, y, bw, bh) in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist())]
            dp.write_text(''.join(lines))
        gt[p], src[p] = read_yolo(dp, w, h), 'nháp'
    return gt, src


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def greedy(gts, preds, same_class, thr):
    """Ghép tham lam theo IoU giảm dần; thr[gi] = ngưỡng IoU của GT gi. Trả về list cặp (gi, pi)."""
    cand = [(iou(g[1:], p[1:]), gi, pi) for gi, g in enumerate(gts) for pi, p in enumerate(preds)
            if (not same_class or g[0] == p[0])]
    cand.sort(reverse=True)
    ug, up, pairs = set(), set(), []
    for v, gi, pi in cand:
        if v < thr[gi]:
            continue
        if gi not in ug and pi not in up:
            ug.add(gi); up.add(pi); pairs.append((gi, pi))
    return pairs


def evaluate_frame(gt_rows, pred_rows, space, stats, min_h=MIN_H):
    gmap, _ = SPACES[space]
    gts, ign, thr = [], [], []
    for c, *b in gt_rows:
        sc = gmap.get(c)
        t = IOU_MOTO if GT_NAMES[c] == 'motorcycle' else IOU
        if sc is None or (b[3] - b[1]) < min_h:
            ign.append((t, *b))
        else:
            gts.append((sc, *b)); thr.append(t)
    # box model trùng vùng bỏ qua -> loại
    preds = [p for p in pred_rows if not any(iou(p[1:], g[1:]) >= g[0] for g in ign)]

    pairs = greedy(gts, preds, same_class=True, thr=thr)
    mg = {g for g, _ in pairs}; mp = {p for _, p in pairs}
    for g, _ in pairs:
        stats[gts[g][0]]['tp'] += 1
    rg = [i for i in range(len(gts)) if i not in mg]
    rp = [i for i in range(len(preds)) if i not in mp]
    conf_pairs = greedy([gts[i] for i in rg], [preds[i] for i in rp], same_class=False, thr=[thr[i] for i in rg])
    cg = {rg[g] for g, _ in conf_pairs}; cp = {rp[p] for _, p in conf_pairs}
    for g, p in conf_pairs:
        stats[gts[rg[g]][0]]['nham_lop'] += 1            # xe thật lớp g bị gán lớp khác
        stats[preds[rp[p]][0]]['nhan_sai_lop'] += 1      # box lớp p là xe lớp khác
    for i in rg:
        if i not in cg:
            stats[gts[i][0]]['bo_sot'] += 1
    for i in rp:
        if i not in cp:
            stats[preds[i][0]]['bao_sai'] += 1
    for g in gts:
        stats[g[0]]['gt'] += 1
    for p in preds:
        stats[p[0]]['pred'] += 1


def pct(a, b):
    return round(100 * a / b, 1) if b else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=50, help='số khung hình mỗi video')
    ap.add_argument('--cand', type=int, default=70, help='số khung ứng viên mỗi video (trước khi loại khung nhòe)')
    ap.add_argument('--only-extract', action='store_true', help='chỉ lấy khung ứng viên để xem/loại tay')
    a = ap.parse_args()

    frames, frame_report = extract_frames(a.n, a.cand)
    if a.only_extract:
        return
    gt, src = load_gt(frames)
    n_hand = sum(v == 'tay' for v in src.values())
    gt_kind = 'tay' if n_hand == len(frames) else ('nháp' if n_hand == 0 else f'trộn ({n_hand} ảnh nhãn tay)')

    results = {}
    for name, w, space, cmap, classes in MODELS:
        model = YOLO(str(ROOT / w))
        per_video = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        for title, p in frames:
            r = model.predict(str(p), imgsz=640, conf=CONF, classes=classes, verbose=False)[0]
            preds = [(cmap[int(c)], *b) for c, b in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist())
                     if int(c) in cmap]
            evaluate_frame(gt[p], preds, space, per_video[title])
            evaluate_frame(gt[p], preds, space, per_video['Tổng 2 video'])
            evaluate_frame(gt[p], preds, space, per_video[NEAR_KEY], min_h=NEAR_H)
        names = SPACES[space][1]
        results[name] = {'weights': w, 'label_space': names, 'videos': {
            v: {names[c]: {**{k: s[k] for k in ('gt', 'tp', 'bo_sot', 'nham_lop', 'pred', 'bao_sai', 'nhan_sai_lop')},
                           'bo_sot_%': pct(s['bo_sot'], s['gt']),
                           'nham_lop_%': pct(s['nham_lop'], s['gt']),
                           'bao_sai_%': pct(s['bao_sai'] + s['nhan_sai_lop'], s['pred']),
                           'recall_%': pct(s['tp'], s['gt'])}
                for c, s in sorted(st.items())}
            for v, st in per_video.items()}}
        print(f'  xong {name}')

    meta = {'frames_per_video': a.n, 'videos': VIDEOS, 'frame_selection': frame_report, 'gt': gt_kind, 'iou': IOU, 'iou_motorcycle': IOU_MOTO, 'conf': CONF,
            'min_gt_height_px': MIN_H, 'near_min_height_px': NEAR_H, 'gt_draft_model': 'yolo26x.pt (COCO) imgsz 1280 conf 0.3'}
    (OUT / 'video_frame_eval.json').write_text(
        json.dumps({'meta': meta, 'results': results}, ensure_ascii=False, indent=2), encoding='utf-8')

    cols = ['motorcycle', 'vehicle', 'car', 'truck', 'bus']
    with open(OUT / 'video_frame_eval.csv', 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(['model', 'video', 'lop', 'so_xe_gt', 'dung', 'bo_sot', 'nham_lop', 'so_box_model',
                     'bao_sai', 'bo_sot_%', 'nham_lop_%', 'bao_sai_%'])
        for m, r in results.items():
            for v, st in r['videos'].items():
                for c in cols:
                    if c in st:
                        s = st[c]
                        wr.writerow([m, v, c, s['gt'], s['tp'], s['bo_sot'], s['nham_lop'], s['pred'],
                                     s['bao_sai'] + s['nhan_sai_lop'], s['bo_sot_%'], s['nham_lop_%'], s['bao_sai_%']])

    def cell(s):
        if s is None:
            return ''
        f = lambda x: '–' if x is None else f'{x:g}%'
        return f"{f(s['bo_sot_%'])} / {f(s['nham_lop_%'])} / {f(s['bao_sai_%'])}"

    md = [f'# Đánh giá định lượng trên khung hình video camera ({len(frames)} khung hình)', '',
          f'Nhãn chuẩn: **{gt_kind}**' + (' (yolo26x COCO, chưa sửa tay — số liệu là ƯỚC LƯỢNG)' if n_hand == 0 else ''),
          '',
          f'{a.n} khung hình cách đều / video, conf {CONF}, ghép box IoU ≥ {IOU} (xe máy ≥ {IOU_MOTO}: box model VN bao cả người lái, nhãn COCO chỉ bao xe), bỏ qua xe cao < {MIN_H}px.',
          'Mỗi ô: **bỏ sót % / nhầm lớp % / báo sai %**',
          '- bỏ sót % = xe thật không có box nào ÷ số xe thật của lớp',
          '- nhầm lớp % = xe thật có box nhưng sai lớp ÷ số xe thật của lớp',
          '- báo sai % = box của model không đúng (không phải xe, hoặc là xe lớp khác) ÷ số box model gán lớp đó',
          '- `vehicle` = ô tô + truck + bus. Ô trống: model không có lớp đó.', '']
    for v in list(VIDEOS) + ['Tổng 2 video', NEAR_KEY]:
        md += [f'## {v}', '', '| Model | ' + ' | '.join(VN[c] for c in cols) + ' |',
               '|---|' + '---|' * len(cols)]
        for m, r in results.items():
            st = r['videos'].get(v, {})
            md.append(f'| {m} | ' + ' | '.join(cell(st.get(c)) for c in cols) + ' |')
        md.append('')
        gts = results['roboflow']['videos'].get(v, {})
        md.append('Số xe thật (GT): ' + ', '.join(f"{VN[c]} {s['gt']}" for c, s in gts.items()))
        md.append('')
    md += ['Lưu ý khi đọc:',
           '- Nhãn nháp sinh từ yolo26x (họ COCO) nên có lợi cho `coco yolo26s` (cùng kiểu vẽ box); các model VN bị thiệt một phần do khác kiểu box.',
           '- Phần lớn xe bị bỏ sót là xe nhỏ/ở xa (box cao < 96px), model chạy imgsz 640 trên khung 1280x720. Bảng "chỉ xe gần" gần với những gì mắt người thấy khi xem video.',
           '- Khung hình hỏng (xám/đứng hình) bị loại tự động, khung nhòe/vỡ loại bằng mắt (`data_video_eval/exclude.txt`). Cam Minh Khai - Tam Trinh mất tín hiệu ~75% thời gian quay, 50 khung chủ yếu lấy trong ~2 phút đầu nên ít đa dạng.',
           '',
           'Số liệu chi tiết (đúng / bỏ sót / nhầm lớp / báo sai theo số lượng): `video_frame_eval.csv`, `video_frame_eval.json`.',
           'Nhận xét định tính gốc: `video_qualitative_eval.md` (không thay đổi).']
    (OUT / 'video_frame_eval.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
