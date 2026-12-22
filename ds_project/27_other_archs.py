"""So sánh với các họ mô hình khác YOLO (torchvision, trọng số COCO, chưa fine-tune).

Cùng tập đánh giá 2 và cùng cách chấm với script 25 (IoU 0.5, xe máy 0.3; bỏ xe cao < 12px; conf 0.35).
Tốc độ đo bằng đồng hồ thật cho mọi mô hình (kể cả YOLO26s để đối chiếu): từ ảnh numpy đến danh sách khung
cuối, có torch.cuda.synchronize, batch 1, FP32, bỏ 10 ảnh khởi động.
Kích thước ảnh: cạnh dài = 640 hoặc 1280 (ảnh camera 1280x720). SSDlite và SSD300 có kích thước cố định.
Ngoài conf 0.35 còn chấm thêm các ngưỡng khác (vì điểm tin cậy của từng họ mô hình phân bố khác nhau).
Ra: ds_project/outputs/other_archs.{json,md}
"""
import importlib.util, json, time
from collections import defaultdict
from pathlib import Path
import cv2, torch, torchvision
from torchvision.models import detection as D
from ultralytics import YOLO, RTDETR

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ev', ROOT / 'ds_project/11_video_frame_eval.py')
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
WORK = ROOT / 'data_video_eval2'
OUT = ROOT / 'ds_project/outputs'
DEV = 'cuda'
TV_TO_GT = {3: 0, 4: 1, 8: 2, 6: 3}   # nhãn COCO-91 của torchvision: car, motorcycle, truck, bus
THRS = (0.2, 0.25, 0.3, 0.35, 0.4, 0.5)

# tên, họ, hàm tạo, trọng số, kích thước cố định (None = theo imgsz)
TV = [
    ('Faster R-CNN R50-FPN v2', 'Hai bước', D.fasterrcnn_resnet50_fpn_v2, 'DEFAULT', None),
    ('Faster R-CNN MobileNetV3-FPN', 'Hai bước', D.fasterrcnn_mobilenet_v3_large_fpn, 'DEFAULT', None),
    ('RetinaNet R50-FPN v2', 'Một bước, anchor', D.retinanet_resnet50_fpn_v2, 'DEFAULT', None),
    ('FCOS R50-FPN', 'Một bước, không anchor', D.fcos_resnet50_fpn, 'DEFAULT', None),
    ('SSD300 VGG16', 'Một bước, nhẹ', D.ssd300_vgg16, 'DEFAULT', 300),
    ('SSDlite320 MobileNetV3', 'Một bước, rất nhẹ', D.ssdlite320_mobilenet_v3_large, 'DEFAULT', 320),
]
YOLOS = [('YOLO26s (COCO)', 'yolo26s.pt'), ('YOLO26s (fine-tune)', 'runs/arch_yolo26s/weights/best.pt'),
         ('YOLOv8s (fine-tune)', 'runs/arch_yolov8s/weights/best.pt'), ('YOLO11s (fine-tune)', 'runs/arch_yolo11s/weights/best.pt'),
         ('YOLO26n (fine-tune)', 'runs/arch_yolo26n/weights/best.pt'), ('RT-DETR-l (fine-tune)', 'runs/arch_rtdetr-l/weights/best.pt')]
# chỉ chấm mô hình fine-tune đã train xong
YOLOS = [(n, w) for n, w in YOLOS if '/' not in w or (ROOT / w).parents[1].joinpath('done.txt').exists()]


FT_TV = [('Faster R-CNN MobileNetV3-FPN (fine-tune)', 'Hai bước', D.fasterrcnn_mobilenet_v3_large_fpn,
          ROOT / 'runs/arch_frcnn_mbv3/weights/best.pt')]


class TVWrap:
    def __init__(self, fn, weights, fixed, ckpt=None):
        self.m = fn(weights=None if ckpt else weights, box_score_thresh=0.05)
        if ckpt:
            self.m.load_state_dict(torch.load(ckpt, map_location='cpu')['model'])
        self.m = self.m.to(DEV).eval()
        self.fixed = fixed
        self.params = sum(p.numel() for p in self.m.parameters())

    def set_size(self, sz):
        if self.fixed is None:  # GeneralizedRCNNTransform: cạnh ngắn -> min_size nhưng cạnh dài <= max_size
            self.m.transform.min_size, self.m.transform.max_size = (sz,), sz

    @torch.inference_mode()
    def __call__(self, img):
        t = torch.from_numpy(img[:, :, ::-1].copy()).to(DEV).permute(2, 0, 1).float() / 255
        o = self.m([t])[0]
        return [(TV_TO_GT[int(c)], *b, float(s)) for c, b, s in
                zip(o['labels'].tolist(), o['boxes'].tolist(), o['scores'].tolist()) if int(c) in TV_TO_GT]


class YWrap:
    def __init__(self, w, cmap, classes):
        self.m, self.cmap, self.classes, self.sz = (RTDETR if 'rtdetr' in w else YOLO)(str(ROOT / w)), cmap, classes, 640
        self.params = sum(p.numel() for p in self.m.model.parameters())

    def set_size(self, sz):
        self.sz = sz

    def __call__(self, img):
        r = self.m.predict(img, imgsz=self.sz, conf=0.05, classes=self.classes, verbose=False)[0]
        return [(self.cmap[int(c)], *b, s) for c, b, s in
                zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist()) if int(c) in self.cmap]


def run(model, imgs, arrs, gt):
    preds, times = {}, []
    for p in imgs[:10]:
        model(arrs[p])
    for p in imgs:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        preds[p] = model(arrs[p])
        torch.cuda.synchronize(); times.append((time.perf_counter() - t0) * 1000)
    ms = sorted(times)[len(times) // 2]  # trung vị
    res = {'ms': round(ms, 1), 'fps': round(1000 / ms, 1), 'nguong': {}}
    for thr in THRS:
        tot = defaultdict(lambda: defaultdict(int))
        for p in imgs:
            ev.evaluate_frame(gt[p], [x[:5] for x in preds[p] if x[5] >= thr], '4cls', tot)
        out = {ev.GT_NAMES[c]: {'bo_sot_%': ev.pct(s['bo_sot'], s['gt']), 'nham_lop_%': ev.pct(s['nham_lop'], s['gt']),
                                'bao_sai_%': ev.pct(s['bao_sai'] + s['nhan_sai_lop'], s['pred'])} for c, s in sorted(tot.items())}
        g = sum(s['gt'] for s in tot.values()); pd = sum(s['pred'] for s in tot.values())
        out['all'] = {'bo_sot_%': ev.pct(sum(s['bo_sot'] for s in tot.values()), g),
                      'nham_lop_%': ev.pct(sum(s['nham_lop'] for s in tot.values()), g),
                      'bao_sai_%': ev.pct(sum(s['bao_sai'] + s['nhan_sai_lop'] for s in tot.values()), pd)}
        res['nguong'][str(thr)] = out
    return res


def main():
    imgs = sorted(p for p in (WORK / 'images').glob('*.jpg') if (WORK / 'labels_gt' / f'{p.stem}.txt').exists())
    arrs, gt = {}, {}
    for p in imgs:
        arrs[p] = cv2.imread(str(p)); h, w = arrs[p].shape[:2]
        gt[p] = ev.read_yolo(WORK / 'labels_gt' / f'{p.stem}.txt', w, h)
    print(len(imgs), 'ảnh;', torch.cuda.get_device_name(0), 'torchvision', torchvision.__version__, flush=True)
    out_f = OUT / 'other_archs.json'
    res = json.load(open(out_f, encoding='utf-8')) if out_f.exists() else {}
    jobs = [(n, fam, lambda fn=fn, w=w, fx=fx: TVWrap(fn, w, fx), fx) for n, fam, fn, w, fx in TV]
    jobs += [(n, fam, lambda fn=fn, c=c: TVWrap(fn, None, None, ckpt=c), None) for n, fam, fn, c in FT_TV
             if c.exists() and (c.parents[1] / 'done.txt').exists()]
    jobs += [(n, 'YOLO (đối chiếu)', lambda w=w: YWrap(w, ev.COCO_TO_GT if w.endswith('yolo26s.pt') and '/' not in w else
                                                     {0: 0, 1: 1, 2: 2, 3: 3},
                                                     list(ev.COCO_TO_GT) if '/' not in w else None), None) for n, w in YOLOS]
    for name, fam, make, fixed in jobs:
        if name in res:
            print('đã có', name); continue
        m = make()
        r = {'ho': fam, 'params_M': round(m.params / 1e6, 1), 'imgsz': {}}
        for sz in ((fixed,) if fixed else (640, 1280)):
            m.set_size(sz)
            r['imgsz'][str(sz)] = run(m, imgs, arrs, gt)
            a = r['imgsz'][str(sz)]['nguong']['0.35']['all']
            print(f"{name} @{sz}: {r['imgsz'][str(sz)]['ms']} ms, bỏ sót {a['bo_sot_%']}%, báo sai {a['bao_sai_%']}%", flush=True)
        res[name] = r
        json.dump(res, open(out_f, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        del m; torch.cuda.empty_cache()
    L = ['# Các họ mô hình khác YOLO (trọng số COCO) trên tập đánh giá 2', '',
         'Ô: bỏ sót % / báo sai % (cả 4 lớp). ms = trung vị thời gian thật mỗi ảnh (batch 1, FP32).', '',
         '| Mô hình | Họ | Tham số (M) | Ảnh | ms | FPS | conf 0.35 | ngưỡng tốt nhất (bỏ sót + báo sai nhỏ nhất) |',
         '|---|---|---|---|---|---|---|---|']
    for name, r in res.items():
        for sz, d in r['imgsz'].items():
            a = d['nguong']['0.35']['all']
            bt = min(d['nguong'], key=lambda t: d['nguong'][t]['all']['bo_sot_%'] + d['nguong'][t]['all']['bao_sai_%'])
            b = d['nguong'][bt]['all']
            L.append(f"| {name} | {r['ho']} | {r['params_M']} | {sz} | {d['ms']} | {d['fps']} | {a['bo_sot_%']} / {a['bao_sai_%']} | "
                     f"{b['bo_sot_%']} / {b['bao_sai_%']} (conf {bt}) |")
    (OUT / 'other_archs.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
