"""Chấm 6 mô hình đã fine-tune ở ảnh 1280 theo từng camera của tập đánh giá, và lưu dự đoán trên vài khung mẫu.

Dùng lại bộ chấm của 11_video_frame_eval.py và các lớp bọc mô hình của 27_other_archs.py (ngưỡng 0.35).
Ra: ds_project/outputs/per_camera.json  {model: {camera: {lop: {bo_sot, gt, nham_lop, bao_sai, pred}}}}
    ds_project/outputs/qual_preds.json  {khung: {model: [[lop, x1, y1, x2, y2, conf], ...]}}
"""
import importlib.util, json
from collections import defaultdict
from pathlib import Path
import cv2, torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('oa', ROOT / 'ds_project/27_other_archs.py')
oa = importlib.util.module_from_spec(spec); spec.loader.exec_module(oa)
ev = oa.ev
SZ, CONF = 1280, 0.35
N_QUAL = 6  # số khung mẫu lưu dự đoán (nhiều xe, có xe tải và xe buýt)


def models():
    for name, w in oa.YOLOS:
        if '(fine-tune)' in name:
            yield name, lambda w=w: oa.YWrap(w, {0: 0, 1: 1, 2: 2, 3: 3}, None)
    for name, _, fn, ckpt in oa.FT_TV:
        yield name, lambda fn=fn, ckpt=ckpt: oa.TVWrap(fn, None, None, ckpt=ckpt)


def main():
    W = oa.WORK
    imgs = sorted(p for p in (W / 'images').glob('*.jpg') if (W / 'labels_gt' / f'{p.stem}.txt').exists())
    arrs, gt = {}, {}
    for p in imgs:
        arrs[p] = cv2.imread(str(p)); h, w = arrs[p].shape[:2]
        gt[p] = ev.read_yolo(W / 'labels_gt' / f'{p.stem}.txt', w, h)
    # khung mẫu: nhiều xe nhất trong các khung có cả xe tải (2) và xe buýt (3), mỗi camera một khung
    cand = sorted((p for p in imgs if {2, 3} <= {g[0] for g in gt[p]}), key=lambda p: -len(gt[p]))
    qual, seen = [], set()
    for p in cand:
        cam = p.stem.rsplit('_f', 1)[0]
        if cam not in seen:
            qual.append(p); seen.add(cam)
        if len(qual) == N_QUAL:
            break
    per_cam, qp = {}, {p.stem: {} for p in qual}
    for name, make in models():
        m = make(); m.set_size(SZ)
        st = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        for p in imgs:
            pr = [x for x in m(arrs[p]) if x[5] >= CONF]
            ev.evaluate_frame(gt[p], [x[:5] for x in pr], '4cls', st[p.stem.rsplit('_f', 1)[0]])
            if p.stem in qp:
                qp[p.stem][name] = [[int(x[0])] + [round(float(v), 1) for v in x[1:5]] + [round(float(x[5]), 3)] for x in pr]
        per_cam[name] = {c: {ev.GT_NAMES[k]: {f: s[f] for f in ('bo_sot', 'gt', 'nham_lop', 'pred')}
                             | {'bao_sai': s['bao_sai'] + s['nhan_sai_lop']} for k, s in d.items()}
                         for c, d in st.items()}
        tot = sum(s['bo_sot'] for d in st.values() for s in d.values()) / sum(s['gt'] for d in st.values() for s in d.values())
        print(f'{name}: bỏ sót {100 * tot:.1f}%', flush=True)
        del m; torch.cuda.empty_cache()
    json.dump(per_cam, open(oa.OUT / 'per_camera.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    json.dump(qp, open(oa.OUT / 'qual_preds.json', 'w', encoding='utf-8'), ensure_ascii=False)
    print('khung mẫu:', [p.stem for p in qual])


if __name__ == '__main__':
    main()
