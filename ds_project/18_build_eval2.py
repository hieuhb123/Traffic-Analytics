"""Bộ đánh giá mở rộng trên nhiều camera (data_video_eval2/), bổ sung cho data_video_eval (2 cam).

Mỗi camera (mã Cxxx.xx, lấy bản ghi lớn nhất, bỏ C140.15 và C053.07 đã dùng):
  1. Lọc khung hỏng (xám / đứng hình) bằng frame_quality của script 11; bỏ cam nếu < 50% khung tốt.
  2. Ứng viên: khung tốt cách nhau 3 giây; nhãn nháp yolo26x (imgsz 1280, conf 0.3).
  3. Chọn PER_CAM khung, hai khung bất kỳ cách nhau >= MIN_GAP giây (tránh lặp cùng một xe):
     trước hết những khung có nhiều xe buýt/xe tải (tối đa PRIORITY khung), phần còn lại rải đều.
Ghi images/, labels_draft/, selection.json. Duyệt tay: 16_gt_review_sheets.py --work data_video_eval2
"""
import importlib.util, json, re, sys
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ev', ROOT / 'ds_project/11_video_frame_eval.py')
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)

WORK = ROOT / 'data_video_eval2'
SKIP = {'C140.15', 'C053.07'}
PER_CAM, PRIORITY, MIN_GAP, STEP = 12, 7, 20, 3
MIN_SIZE = 5e6


def main():
    (WORK / 'images').mkdir(parents=True, exist_ok=True)
    (WORK / 'labels_draft').mkdir(exist_ok=True)
    best = {}
    for p in ev.REC.glob('*.mp4'):
        m = re.search(r'C\d{3}\.\d{2}', p.name)
        if not m or m.group() in SKIP or p.stat().st_size < MIN_SIZE: continue
        if m.group() not in best or p.stat().st_size > best[m.group()].stat().st_size:
            best[m.group()] = p
    teacher = YOLO(str(ROOT / 'yolo26x.pt'))
    sel = {}
    for code, p in sorted(best.items()):
        bad = ev.frame_quality(p)
        cap = cv2.VideoCapture(str(p)); fps = cap.get(cv2.CAP_PROP_FPS) or 15
        good = np.flatnonzero(~bad)
        if len(good) < 0.5 * len(bad):
            print(code, f'bo qua: chi {len(good)}/{len(bad)} khung tot'); continue
        cands, last = [], -1e9
        for fi in good:
            if fi - last >= STEP * fps: cands.append(int(fi)); last = fi
        info = []
        for fi in cands:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, im = cap.read()
            if not ok: continue
            r = teacher.predict(im, imgsz=1280, conf=0.3, classes=list(ev.COCO_TO_GT), verbose=False)[0]
            rows = [(ev.COCO_TO_GT[int(c)], b) for c, b in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist())]
            nb = sum(c == 3 for c, _ in rows); nt = sum(c == 2 for c, _ in rows)
            info.append({'fi': fi, 'rows': rows, 'score': 3 * nb + 2 * nt, 'n': len(rows)})
        gap = MIN_GAP * fps
        chosen = []
        ok_gap = lambda f: all(abs(f - c['fi']) >= gap for c in chosen)
        for it in sorted(info, key=lambda x: -x['score']):
            if len(chosen) >= PRIORITY or it['score'] == 0: break
            if ok_gap(it['fi']): chosen.append(it)
        rest = [it for it in info if it['n'] > 0]
        # rải đều phần còn lại: duyệt theo thứ tự cách đều, lấy khung thỏa khoảng cách
        order = sorted(rest, key=lambda x: x['fi'])
        step = max(1, len(order) // (PER_CAM * 2))
        for it in order[::step] + order:
            if len(chosen) >= PER_CAM: break
            if ok_gap(it['fi']): chosen.append(it)
        for it in chosen:
            cap.set(cv2.CAP_PROP_POS_FRAMES, it['fi']); _, it['im'] = cap.read()
            key = f"{code.replace('.', '_')}_f{it['fi']:05d}"
            cv2.imwrite(str(WORK / 'images' / f'{key}.jpg'), it['im'], [cv2.IMWRITE_JPEG_QUALITY, 95])
            (WORK / 'labels_draft' / f'{key}.txt').write_text(''.join(
                f'{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n' for c, (x, y, w, h) in it['rows']))
        cap.release()
        sel[code] = {'video': p.name, 'good': f'{len(good)}/{len(bad)}', 'cands': len(info),
                     'frames': sorted(it['fi'] for it in chosen),
                     'bus': sum(c == 3 for it in chosen for c, _ in it['rows']),
                     'truck': sum(c == 2 for it in chosen for c, _ in it['rows'])}
        print(code, sel[code], flush=True)
    json.dump(sel, open(WORK / 'selection.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
