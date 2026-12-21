"""So sánh kiến trúc: vì sao chọn YOLO26s.

Chấm nhiều mô hình trên tập đánh giá 2 (215 khung, 23 camera, nhãn sửa tay) theo đúng cách chấm của
script 20 (IoU 0.5, xe máy 0.3; bỏ xe cao < 12px; conf 0.35), và đo trên chính RTX 3050 Laptop:
số tham số, GFLOPs, thời gian tiền xử lý / suy luận / hậu xử lý (ms/ảnh, batch 1) ở ảnh 640 và 1280.

Hai nhóm mô hình:
  coco  : trọng số COCO gốc, chưa fine-tune (chỉ ánh xạ 4 lớp COCO) -> so sánh "xuất phát điểm".
  ft    : các mô hình đã fine-tune cùng công thức trên bộ trộn + HN (runs/arch_<tên>/weights/best.pt,
          do --train tạo) -> so sánh công bằng sau huấn luyện.

Chạy:
  python ds_project/25_arch_compare.py                 # chỉ nhóm coco (vài phút/mô hình)
  python ds_project/25_arch_compare.py --train yolo11s # fine-tune một kiến trúc theo công thức chung
  python ds_project/25_arch_compare.py --ft            # chấm thêm các mô hình fine-tune đã có
Ra: ds_project/outputs/arch_compare.{json,md}
"""
import argparse, importlib.util, json, time
from collections import defaultdict
from pathlib import Path
import cv2, torch
from ultralytics import YOLO, RTDETR

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ev', ROOT / 'ds_project/11_video_frame_eval.py')
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
WORK = ROOT / 'data_video_eval2'
OUT = ROOT / 'ds_project/outputs'
DATA_HN = 'C:/traffic_data/data_mix_hn.yaml'
ID4 = {0: 0, 1: 1, 2: 2, 3: 3}

# tên hiển thị, file trọng số COCO
ARCHS = [
    ('YOLOv8n', 'yolov8n.pt'), ('YOLOv8s', 'yolov8s.pt'), ('YOLOv8m', 'yolov8m.pt'),
    ('YOLO11n', 'yolo11n.pt'), ('YOLO11s', 'yolo11s.pt'), ('YOLO11m', 'yolo11m.pt'),
    ('YOLO26n', 'yolo26n.pt'), ('YOLO26s', 'yolo26s.pt'), ('YOLO26m', 'yolo26m.pt'),
    ('RT-DETR-l', 'rtdetr-l.pt'),
    ('YOLO26x (thầy)', 'yolo26x.pt'),
]
# Công thức fine-tune chung (giống giai đoạn HN, nhưng khởi tạo thẳng từ COCO cho mọi kiến trúc)
TRAIN = dict(data=DATA_HN, imgsz=640, epochs=30, patience=8, batch=8, optimizer='auto', close_mosaic=5,
             workers=4, seed=0, deterministic=True, amp=True, plots=True, exist_ok=True)


def load(w):
    return RTDETR(w) if 'rtdetr' in Path(w).name else YOLO(w)


def model_info(m):
    from ultralytics.utils.torch_utils import get_num_params, get_flops
    return round(get_num_params(m.model) / 1e6, 2), round(get_flops(m.model, 640), 1)  # GFLOPs ở ảnh 640


def speed(m, imgs, sz, n=100):
    """Trung bình ms/ảnh (pre, inf, post) batch 1 trên GPU, bỏ 10 ảnh khởi động."""
    for p in imgs[:10]:
        m.predict(str(p), imgsz=sz, conf=0.25, verbose=False)
    acc = defaultdict(float)
    sel = (imgs * (n // len(imgs) + 1))[:n]
    for p in sel:
        r = m.predict(str(p), imgsz=sz, conf=0.25, verbose=False)[0]
        for k, v in r.speed.items():
            acc[k] += v
    s = {k: round(v / len(sel), 2) for k, v in acc.items()}
    s['total'] = round(sum(s.values()), 2)
    s['fps'] = round(1000 / s['total'], 1)
    return s


def score(m, imgs, gt, sz, cmap, classes):
    tot = defaultdict(lambda: defaultdict(int)); near = defaultdict(lambda: defaultdict(int))
    for p in imgs:
        r = m.predict(str(p), imgsz=sz, conf=0.25, classes=classes, verbose=False)[0]
        pr = [(cmap[int(c)], *b) for c, b, s in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist())
              if int(c) in cmap and s >= ev.CONF]
        ev.evaluate_frame(gt[p], pr, '4cls', tot)
        ev.evaluate_frame(gt[p], pr, '4cls', near, min_h=ev.NEAR_H)

    def summ(st):
        out = {ev.GT_NAMES[c]: {'gt': s['gt'], 'bo_sot_%': ev.pct(s['bo_sot'], s['gt']),
                                'nham_lop_%': ev.pct(s['nham_lop'], s['gt']),
                                'bao_sai_%': ev.pct(s['bao_sai'] + s['nhan_sai_lop'], s['pred'])} for c, s in sorted(st.items())}
        g = sum(s['gt'] for s in st.values()); pd = sum(s['pred'] for s in st.values())
        out['all'] = {'gt': g, 'bo_sot_%': ev.pct(sum(s['bo_sot'] for s in st.values()), g),
                      'nham_lop_%': ev.pct(sum(s['nham_lop'] for s in st.values()), g),
                      'bao_sai_%': ev.pct(sum(s['bao_sai'] + s['nhan_sai_lop'] for s in st.values()), pd)}
        return out
    return {'tat_ca': summ(tot), 'xe_gan': summ(near)}


def vn_test_map(m, sz=640):
    """mAP trên tập test Roboflow VN (chỉ cho mô hình fine-tune, cùng thứ tự 4 lớp)."""
    r = m.val(data=str(ROOT / 'data_mix_4cls/data.yaml'), split='test', imgsz=sz, batch=8, verbose=False, plots=False)
    return {'map50': round(float(r.box.map50), 3), 'map50_95': round(float(r.box.map), 3)}


def train(arch, batch=None, epochs=None):
    w = f'{arch.lower()}.pt'
    run = ROOT / f'runs/arch_{Path(w).stem}'
    if (run / 'done.txt').exists():
        print('đã train xong', run); return
    t0 = time.time()
    last = run / 'weights/last.pt'
    try:
        if last.exists():  # bị ngắt giữa chừng -> train tiếp
            load(str(last)).train(resume=True)
        else:
            load(w).train(project=str(ROOT / 'runs'), name=run.name, **{**TRAIN, **({'batch': batch} if batch else {}), **({'epochs': epochs} if epochs else {})})
    except torch.OutOfMemoryError:  # cỡ m có thể tràn 4 GB -> batch 4, ghi lại trong args.yaml
        torch.cuda.empty_cache()
        load(w).train(project=str(ROOT / 'runs'), name=run.name, **{**TRAIN, 'batch': 4})
    (run / 'done.txt').write_text(f'{(time.time() - t0) / 3600:.2f} giờ\n', encoding='utf-8')
    print(f'xong {arch}: {(time.time() - t0) / 3600:.2f} giờ', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', help='fine-tune một kiến trúc, ví dụ yolo11s')
    ap.add_argument('--batch', type=int, help='đổi batch khi train (cỡ m tràn 4 GB ở batch 8)')
    ap.add_argument('--epochs', type=int, help='đổi số epoch tối đa khi train')
    ap.add_argument('--ft', action='store_true', help='chấm thêm các mô hình runs/arch_*/weights/best.pt')
    ap.add_argument('--only', nargs='*', help='chỉ chấm các file trọng số này (tên file COCO)')
    a = ap.parse_args()
    if a.train:
        return train(a.train, a.batch, a.epochs)

    imgs = sorted(p for p in (WORK / 'images').glob('*.jpg') if (WORK / 'labels_gt' / f'{p.stem}.txt').exists())
    gt = {}
    for p in imgs:
        h, w = cv2.imread(str(p)).shape[:2]
        gt[p] = ev.read_yolo(WORK / 'labels_gt' / f'{p.stem}.txt', w, h)
    print(len(imgs), 'ảnh;', torch.cuda.get_device_name(0), flush=True)

    out_f = OUT / 'arch_compare.json'
    res = json.load(open(out_f, encoding='utf-8')) if out_f.exists() else {'gpu': torch.cuda.get_device_name(0), 'ket_qua': {}}
    jobs = [('coco', n, w, ev.COCO_TO_GT, list(ev.COCO_TO_GT)) for n, w in ARCHS if not a.only or w in a.only]
    if a.ft:
        for n, w in ARCHS:
            b = ROOT / f'runs/arch_{Path(w).stem}/weights/best.pt'
            if b.exists() and (b.parents[1] / 'done.txt').exists():  # bỏ qua mô hình đang train dở
                jobs.append(('ft', n, str(b), ID4, None))
    for grp, name, w, cmap, classes in jobs:
        key = f'{grp}|{name}'
        if key in res['ket_qua']:
            if res['ket_qua'][key].get('params_M') is None:  # bản cũ thiếu số tham số
                res['ket_qua'][key]['params_M'], res['ket_qua'][key]['gflops'] = model_info(load(w))
                json.dump(res, open(out_f, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            print('đã có', key); continue
        m = load(w)
        params, gflops = model_info(m)
        r = {'nhom': grp, 'ten': name, 'weights': w, 'params_M': params, 'gflops': gflops, 'imgsz': {}}
        for sz in (640, 1280):
            coco = res['ket_qua'].get(f'coco|{name}')
            if grp == 'ft' and coco:  # cùng kiến trúc với bản COCO -> dùng lại tốc độ đã đo lúc GPU rảnh
                sp = coco['imgsz'].get(str(sz), coco['imgsz'].get(sz))['toc_do']
            else:
                sp = speed(m, imgs, sz)
            r['imgsz'][sz] = {'toc_do': sp, **score(m, imgs, gt, sz, cmap, classes)}
        if grp == 'ft':
            r['vn_test'] = vn_test_map(m)
        res['ket_qua'][key] = r
        a640 = r['imgsz'][640]['tat_ca']['all']
        print(f"{key}: {params}M {gflops}G | 640: {r['imgsz'][640]['toc_do']['total']} ms, "
              f"bỏ sót {a640['bo_sot_%']}%, báo sai {a640['bao_sai_%']}%", flush=True)
        json.dump(res, open(out_f, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        del m; torch.cuda.empty_cache()
    write_md(res)


def write_md(res):
    vn = {'car': 'ô tô', 'motorcycle': 'xe máy', 'truck': 'xe tải', 'bus': 'xe buýt', 'all': 'tất cả'}
    L = [f"# So sánh kiến trúc trên tập đánh giá 2 ({res['gpu']}, batch 1)", '',
         'Ô lớp: bỏ sót % / báo sai %. Tốc độ = tiền xử lý + suy luận + hậu xử lý (ms/ảnh).', '']
    for grp, title in (('coco', 'Trọng số COCO, chưa fine-tune'), ('ft', 'Fine-tune cùng công thức trên bộ trộn + HN')):
        rows = [r for r in res['ket_qua'].values() if r['nhom'] == grp]
        if not rows:
            continue
        for sz in ('640', '1280'):
            L += [f'## {title} — ảnh {sz}', '',
                  '| Mô hình | Tham số (M) | GFLOPs | ms/ảnh (hậu xử lý) | FPS | ' + ' | '.join(vn.values()) +
                  (' | mAP50-95 VN test |' if grp == 'ft' else ' |'),
                  '|---' * (5 + len(vn) + (grp == 'ft')) + '|']
            for r in rows:
                d = r['imgsz'][sz] if sz in r['imgsz'] else r['imgsz'][int(sz)]
                t = d['toc_do']
                cells = ' | '.join(f"{d['tat_ca'][k]['bo_sot_%']} / {d['tat_ca'][k]['bao_sai_%']}" if k in d['tat_ca'] else '–'
                                   for k in vn)
                extra = f" | {r['vn_test']['map50_95']}" if grp == 'ft' else ''
                L.append(f"| {r['ten']} | {r['params_M']} | {r['gflops']} | {t['total']} ({t.get('postprocess', 0)}) | "
                         f"{t['fps']} | {cells}{extra} |")
            L.append('')
    (OUT / 'arch_compare.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('ghi', OUT / 'arch_compare.md')


if __name__ == '__main__':
    main()
