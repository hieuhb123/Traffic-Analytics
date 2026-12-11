"""Trộn các bộ dữ liệu về 4 lớp chung (car, motorcycle, truck, bus) -> data_mix_4cls/

Vai trò từng nguồn:
  VN roboflow (data/)        : nòng cốt, giữ nguyên, nhân VN_REPEAT lần trong train (hard link tên khác)
  vehicledataset (Malaysia)  : motorcycle giữ nguyên; vehicle -> car/truck/bus bằng model thầy
  tesi (Montreal, camera cao): bus giữ nguyên; vehicle -> car/truck/bus/motorcycle bằng model thầy;
                               bỏ construction (cọc/rào), cyclist, pedestrian;
                               bổ sung xe máy bằng model vehicledataset 2 lớp (conf cao, không trùng box sẵn có)
  BD roadvehicle             : giữ 4 lớp như hiện tại

Gán lớp cho box vehicle: GIỮ NGUYÊN tọa độ box gốc (người gắn), chỉ chọn lớp.
  Model thầy = yolo26x COCO. Box thầy khớp box gốc (IoU >= TEACH_IOU) -> lấy lớp thầy,
  không khớp -> 'car' (mặc định) và được đếm là "không khớp".
  Ảnh có tỉ lệ box không khớp > MAX_UNMATCHED bị bỏ (tránh gán đại car hàng loạt cho ảnh nhòe).

Val để chọn checkpoint = valid của VN. Valid của từng nguồn cũng được xử lý (val_<nguồn>/)
để báo cáo riêng.  Mỗi box có ghi nguồn gốc trong provenance.json (để vẽ ảnh kiểm tra).

Chạy: .venv/Scripts/python.exe ds_project/12_build_mix_dataset.py
"""
import argparse
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / 'data_mix_4cls'
NAMES = ['car', 'motorcycle', 'truck', 'bus']
CAR, MOTO, TRUCK, BUS = 0, 1, 2, 3
COCO2MIX = {2: CAR, 3: MOTO, 7: TRUCK, 5: BUS}
TEACH_IOU = 0.5
TEACH_CONF = 0.2
ADD_TESI_MOTO = False        # TẮT: kiểm tra bằng mắt thấy gán người đi bộ thành xe máy, chỉ thêm được ~14 box
STRICT_TRUCK_CONF = 0.6
STRICT_DEMOTE = 0.3
MOTO_ADD_CONF = 0.5          # ngưỡng conf khi bổ sung xe máy cho tesi
MOTO_ADD_MAX_IOU = 0.3       # box xe máy bổ sung không được trùng box sẵn có quá mức này
MAX_UNMATCHED = 0.3          # chỉ tính box lớn: xe nhỏ/xa không khớp -> car gần như luôn đúng
SMALL_H = 0.06               # box cao < 6% ảnh coi là xe nhỏ/xa
DEMOTE = 0.5                 # bus->truck / truck->car nếu lớp kia có conf >= DEMOTE x conf lớp được chọn
VN_REPEAT = 3
SAMPLE = {'tesi': 2000, 'vehicleds': 2500}        # số ảnh train lấy mẫu
VAL_SAMPLE = {'tesi': 500, 'vehicleds': None}     # None = lấy hết

SRC = {
    'vn': ROOT / 'data',
    'vehicleds': ROOT / 'data_vehicleds_raw',     # 0 motorcycle, 1 vehicle
    'tesi': ROOT / 'data_tesi_raw',               # 0 bus, 1 construction, 2 cyclist, 3 pedestrian, 4 vehicle
    'bd': ROOT / 'data_roadvehicle_4cls',         # car, motorcycle, truck, bus
}


def read_labels(lp):
    """YOLO bbox hoặc polygon -> list (cls, cx, cy, w, h); bỏ dòng trùng."""
    rows, seen = [], set()
    if not lp.exists():
        return rows
    for line in lp.read_text().splitlines():
        p = line.split()
        if len(p) > 5 and len(p) % 2 == 1:
            xs, ys = list(map(float, p[1::2])), list(map(float, p[2::2]))
            p = [p[0], (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
        if len(p) != 5:
            continue
        r = (int(p[0]), *map(float, p[1:]))
        key = tuple(round(v, 5) for v in r)
        if key not in seen:
            seen.add(key)
            rows.append(r)
    return rows


def xyxy(r):
    _, cx, cy, w, h = r
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-12)


def image_of(split_dir, stem):
    for ext in ('.jpg', '.jpeg', '.png', '.bmp', '.webp'):
        p = split_dir / 'images' / (stem + ext)
        if p.exists():
            return p
    return None


def link(src, dst):
    if not dst.exists():
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


class Teacher:
    def __init__(self):
        self.big = YOLO(str(ROOT / 'yolo26x.pt'))
        self.moto = YOLO(str(ROOT / 'runs/vehicleds_2cls_yolo26s/weights/best.pt'))

    def coco(self, img):
        r = self.big.predict(str(img), imgsz=1024, conf=TEACH_CONF, classes=list(COCO2MIX), verbose=False)[0]
        return [(COCO2MIX[int(c)], float(s), tuple(b)) for c, s, b in
                zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxyn.tolist())]

    def motos(self, img):
        r = self.moto.predict(str(img), imgsz=640, conf=MOTO_ADD_CONF, classes=[0], verbose=False)[0]
        return [(float(s), tuple(b)) for s, b in zip(r.boxes.conf.tolist(), r.boxes.xyxyn.tolist())]


def assign(vehicle_boxes, teacher_boxes, allowed, strict=False):
    """Với mỗi box gốc: gom mọi box thầy trùng (IoU >= TEACH_IOU, NMS của thầy theo từng lớp nên
    một xe có thể có box car + truck + bus), lấy conf cao nhất mỗi lớp, chọn lớp conf cao nhất.
    Sửa nhầm lẫn hay gặp của COCO (kiểm tra bằng mắt): xe tải/xe bồn -> bus, SUV/xe van -> truck:
      bus  -> truck nếu conf(truck) >= DEMOTE * conf(bus)
      truck -> car  nếu conf(car)   >= DEMOTE * conf(truck)
    strict (tesi: ảnh Montreal nhỏ/nhòe, SUV hay bị gán truck): truck chỉ khi conf >= STRICT_TRUCK_CONF
      và conf(car) < STRICT_DEMOTE * conf(truck); xe máy chỉ khi conf >= 0.5.
    Không có box thầy nào trùng -> 'car' mặc định."""
    out = []
    for v in vehicle_boxes:
        best = defaultdict(float)
        for c, s, b in teacher_boxes:
            if c in allowed and iou(xyxy(v), b) >= TEACH_IOU:
                best[c] = max(best[c], s)
        if not best:
            out.append((CAR, 'mac_dinh_car'))
            continue
        c = max(best, key=best.get)
        if c == BUS and best[TRUCK] >= DEMOTE * best[BUS]:
            c = TRUCK
        if c == TRUCK and best[CAR] >= DEMOTE * best[TRUCK]:
            c = CAR
        if strict and c == TRUCK and (best[TRUCK] < STRICT_TRUCK_CONF or best[CAR] >= STRICT_DEMOTE * best[TRUCK]):
            c = CAR
        if strict and c == MOTO and best[MOTO] < 0.5:
            c = CAR
        out.append((c, 'thay'))
    return out


def process(name, split, out_split, teacher, sample, stats, prov, rng, repeat=1, prefix=None):
    sdir = SRC[name] / split
    if not (sdir / 'images').exists():
        return
    stems = sorted(p.stem for p in (sdir / 'images').iterdir())
    if sample and sample < len(stems):
        stems = sorted(rng.sample(stems, sample))
    (DST / out_split / 'images').mkdir(parents=True, exist_ok=True)
    (DST / out_split / 'labels').mkdir(parents=True, exist_ok=True)
    st = stats[f'{name}/{split}->{out_split}']
    for k, stem in enumerate(stems):
        img = image_of(sdir, stem)
        if img is None:
            continue
        rows = read_labels(sdir / 'labels' / f'{stem}.txt')
        out, how = [], []
        if name in ('vn', 'bd'):
            out = [r for r in rows]
            how = ['goc'] * len(out)
        else:
            if name == 'vehicleds':
                keep = [(MOTO, *r[1:]) for r in rows if r[0] == 0]
                veh = [r for r in rows if r[0] == 1]
                allowed = {CAR, TRUCK, BUS}
            else:  # tesi
                keep = [(BUS, *r[1:]) for r in rows if r[0] == 0]
                veh = [r for r in rows if r[0] == 4]
                allowed = {CAR, TRUCK, MOTO}          # bus của tesi đã có nhãn người gắn
            st['bo_lop_khac'] += sum(r[0] in (1, 2, 3) for r in rows) if name == 'tesi' else 0
            tb = teacher.coco(img) if veh else []
            lab = assign(veh, tb, allowed, strict=(name == 'tesi'))
            n_un = sum(h == 'mac_dinh_car' for _, h in lab)
            big = [h for (_, h), v in zip(lab, veh) if v[4] >= SMALL_H]
            n_big_un = sum(h == 'mac_dinh_car' for h in big)
            st['vehicle_box'] += len(veh)
            st['khong_khop'] += n_un
            st['vehicle_box_lon'] += len(big)
            st['khong_khop_box_lon'] += n_big_un
            if big and n_big_un / len(big) > MAX_UNMATCHED:
                st['anh_bo_vi_khong_khop'] += 1
                continue
            out = keep + [(c, *v[1:]) for (c, _), v in zip(lab, veh)]
            how = ['goc'] * len(keep) + [h for _, h in lab]
            if name == 'tesi' and ADD_TESI_MOTO:
                existing = [xyxy(r) for r in rows]           # mọi box gốc, kể cả cyclist/pedestrian/construction
                for s, b in teacher.motos(img):
                    if all(iou(b, e) < MOTO_ADD_MAX_IOU for e in existing):
                        cx, cy, w, h = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]
                        out.append((MOTO, cx, cy, w, h)); how.append('them_xe_may')
                        existing.append(b)
                        st['xe_may_them'] += 1
        for r, h in zip(out, how):
            st[f'{NAMES[r[0]]}'] += 1
            st[f'cach_gan:{h}'] += 1
        st['anh'] += 1
        text = ''.join(f'{r[0]} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}\n' for r in out)
        for rep in range(repeat):
            base = f'{prefix or name}{rep if repeat > 1 else ""}__{stem}'
            link(img, DST / out_split / 'images' / f'{base}{img.suffix}')
            (DST / out_split / 'labels' / f'{base}.txt').write_text(text)
        if name in ('vehicleds', 'tesi'):
            prov[f'{out_split}/{prefix or name}__{stem}{img.suffix}'] = how
        if (k + 1) % 250 == 0:
            print(f'    {name}/{split}: {k + 1}/{len(stems)}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    if DST.exists():
        shutil.rmtree(DST)
    teacher = Teacher()
    stats = defaultdict(Counter)
    prov = {}
    # train
    process('vn', 'train', 'train', teacher, None, stats, prov, rng, repeat=VN_REPEAT)
    process('bd', 'train', 'train', teacher, None, stats, prov, rng)
    process('vehicleds', 'train', 'train', teacher, SAMPLE['vehicleds'], stats, prov, rng)
    process('tesi', 'train', 'train', teacher, SAMPLE['tesi'], stats, prov, rng)
    # val chọn checkpoint = VN valid; VN test giữ để báo cáo
    process('vn', 'valid', 'valid', teacher, None, stats, prov, rng)
    process('vn', 'test', 'test', teacher, None, stats, prov, rng)
    # val riêng từng nguồn (báo cáo)
    process('bd', 'valid', 'val_bd', teacher, None, stats, prov, rng)
    process('vehicleds', 'valid', 'val_vehicleds', teacher, VAL_SAMPLE['vehicleds'], stats, prov, rng)
    process('tesi', 'valid', 'val_tesi', teacher, VAL_SAMPLE['tesi'], stats, prov, rng)

    (DST / 'data.yaml').write_text(
        f'path: {DST.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\n'
        f'nc: 4\nnames:\n' + ''.join(f'- {n}\n' for n in NAMES))
    for s in ('val_bd', 'val_vehicleds', 'val_tesi'):
        (DST / f'data_{s}.yaml').write_text(
            f'path: {DST.as_posix()}\ntrain: train/images\nval: {s}/images\nnc: 4\nnames:\n'
            + ''.join(f'- {n}\n' for n in NAMES))
    (DST / 'provenance.json').write_text(json.dumps(prov, ensure_ascii=False))

    report = {k: dict(v) for k, v in stats.items()}
    for k, v in report.items():
        if v.get('vehicle_box'):
            v['ti_le_khong_khop_%'] = round(100 * v['khong_khop'] / v['vehicle_box'], 1)
            v['ti_le_khong_khop_box_lon_%'] = round(100 * v['khong_khop_box_lon'] / max(1, v['vehicle_box_lon']), 1)
    tot = Counter()
    for k, v in stats.items():
        if k.endswith('->train'):
            tot.update({n: v[n] for n in NAMES})
            tot['anh'] += v['anh'] * (VN_REPEAT if k.startswith('vn/') else 1)
    report['TONG_train (VN da nhan lan)'] = {**{n: sum(stats[k][n] * (VN_REPEAT if k.startswith('vn/') else 1)
                                                   for k in stats if k.endswith('->train')) for n in NAMES},
                                             'anh': tot['anh']}
    out = ROOT / 'ds_project/outputs/mix_dataset_stats.json'
    out.write_text(json.dumps({'config': {'teacher': 'yolo26x.pt imgsz 1024 conf 0.2', 'teach_iou': TEACH_IOU,
                                          'max_unmatched_per_image': MAX_UNMATCHED, 'small_h': SMALL_H, 'demote': DEMOTE, 'vn_repeat': VN_REPEAT,
                                          'sample': SAMPLE, 'val_sample': VAL_SAMPLE,
                                          'moto_add_conf': MOTO_ADD_CONF, 'seed': a.seed},
                               'stats': report}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
