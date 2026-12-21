"""Fine-tune Faster R-CNN MobileNetV3-FPN (torchvision) trên bộ trộn + HN, cùng dữ liệu và cỡ ảnh với các mô hình YOLO.

- Dữ liệu: C:/traffic_data/data_mix_hn.yaml (nhãn YOLO 4 lớp: car, motorcycle, truck, bus).
- Giữ nguyên đầu phân loại 91 lớp COCO và gán nhãn vào đúng mã COCO (car 3, motorcycle 4, truck 8, bus 6), giống
  cách Ultralytics giữ đầu COCO theo tên lớp -> tận dụng trọng số huấn luyện trước.
- Ảnh: cạnh dài 640 (như imgsz 640 của YOLO); tăng cường: lật ngang.
- SGD momentum 0.9, wd 1e-4, lr 0.01 (batch 8), khởi động 1000 bước, giảm cosine; AMP.
- Mỗi epoch chấm mAP@50-95 trên tập val (cùng tập val với YOLO) bằng hàm ap_per_class của Ultralytics;
  giữ best.pt theo mAP val như YOLO. Bị ngắt thì chạy lại sẽ tiếp từ last.pt.
Ra: runs/arch_frcnn_mbv3/{weights/best.pt, weights/last.pt, results.csv, done.txt}

Chạy: python ds_project/30_train_frcnn.py [--epochs 12] [--batch 8]
       python ds_project/30_train_frcnn.py --val-only <weights> --data <data.yaml> --split test   # mAP tập test
"""
import argparse, csv, math, random, time
from pathlib import Path
import cv2, numpy as np, torch, yaml
from torch.utils.data import Dataset, DataLoader
from torchvision.models import detection as D
from torchvision.ops import box_iou
from ultralytics.utils.metrics import ap_per_class

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/arch_frcnn_mbv3'
YOLO_TO_COCO = {0: 3, 1: 4, 2: 8, 3: 6}
COCO_TO_YOLO = {v: k for k, v in YOLO_TO_COCO.items()}
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')


def list_images(data_yaml, split):
    cfg = yaml.safe_load(open(data_yaml, encoding='utf-8'))
    base = Path(cfg.get('path', Path(data_yaml).parent))
    entries = cfg[split] if isinstance(cfg[split], list) else [cfg[split]]
    out = []
    for e in entries:
        p = Path(e) if Path(e).is_absolute() else base / e
        if p.suffix == '.txt':
            out += [Path(l.strip()) for l in open(p, encoding='utf-8') if l.strip()]
        else:
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in IMG_EXT)
    return out


def label_path(img):
    s = str(img).replace('\\', '/')
    i = s.rfind('/images/')
    return Path(s[:i] + '/labels/' + s[i + 8:]).with_suffix('.txt')


def read_labels(img, w, h):
    lp, boxes, cls = label_path(img), [], []
    if lp.exists():
        for line in open(lp, encoding='utf-8'):
            v = line.split()
            if len(v) < 5:
                continue
            c, x, y, bw, bh = int(v[0]), *map(float, v[1:5])
            x1, y1, x2, y2 = (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h
            if x2 - x1 >= 1 and y2 - y1 >= 1 and c in YOLO_TO_COCO:
                boxes.append([x1, y1, x2, y2]); cls.append(c)
    return np.array(boxes, np.float32).reshape(-1, 4), np.array(cls, np.int64)


class YoloDet(Dataset):
    def __init__(self, imgs, train):
        self.imgs, self.train = imgs, train

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        p = self.imgs[i]
        im = cv2.imread(str(p))[:, :, ::-1]
        h, w = im.shape[:2]
        b, c = read_labels(p, w, h)
        if self.train and random.random() < 0.5:
            im = im[:, ::-1]
            b = b.copy(); b[:, [0, 2]] = w - b[:, [2, 0]]
        t = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255
        tgt = {'boxes': torch.from_numpy(b), 'labels': torch.tensor([YOLO_TO_COCO[int(k)] for k in c], dtype=torch.int64),
               'yolo_cls': torch.from_numpy(c)}
        return t, tgt


def collate(b):
    return tuple(zip(*b))


def build(imgsz, weights='DEFAULT'):
    m = D.fasterrcnn_mobilenet_v3_large_fpn(weights=weights, box_score_thresh=0.001, box_detections_per_img=300)
    m.transform.min_size, m.transform.max_size = (imgsz,), imgsz
    return m


@torch.inference_mode()
def evaluate(model, loader, dev):
    """mAP@50 và mAP@50-95 cho 4 lớp, cùng cách tính với validator của Ultralytics."""
    model.eval()
    iouv = torch.linspace(0.5, 0.95, 10)
    tps, confs, pcls, tcls = [], [], [], []
    for ims, tg in loader:
        outs = model([x.to(dev) for x in ims])
        for o, t in zip(outs, tg):
            keep = torch.tensor([int(l) in COCO_TO_YOLO for l in o['labels'].tolist()], dtype=torch.bool)
            pb, ps = o['boxes'].cpu()[keep], o['scores'].cpu()[keep]
            pc = torch.tensor([COCO_TO_YOLO[int(l)] for l in o['labels'].cpu()[keep].tolist()], dtype=torch.int64)
            order = ps.argsort(descending=True); pb, ps, pc = pb[order], ps[order], pc[order]
            gc, gb = t['yolo_cls'], t['boxes']
            correct = np.zeros((len(pc), 10), bool)
            if len(pc) and len(gc):
                iou = (box_iou(gb, pb) * (gc[:, None] == pc[None])).numpy()
                matched = np.zeros((len(gc), 10), bool)
                for j in np.flatnonzero((iou >= 0.5).any(0)):
                    avail = np.where(matched, 0, iou[:, j, None])
                    k = avail.argmax(0)
                    correct[j] = avail[k, range(10)] >= iouv.numpy()
                    matched[k, range(10)] |= correct[j]
            tps.append(correct); confs.append(ps.numpy()); pcls.append(pc.numpy()); tcls.append(gc.numpy())
    r = ap_per_class(np.concatenate(tps), np.concatenate(confs), np.concatenate(pcls), np.concatenate(tcls))
    ap = r[5]
    return float(ap[:, 0].mean()), float(ap.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='C:/traffic_data/data_mix_hn.yaml')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--max-iters', type=int, default=0, help='chỉ để thử: dừng sau n bước')
    ap.add_argument('--val-only')
    ap.add_argument('--split', default='val')
    ap.add_argument('--out', help='ghi kết quả --val-only ra file json')
    a = ap.parse_args()
    dev = 'cuda'
    torch.manual_seed(0); random.seed(0); np.random.seed(0)

    if a.val_only:
        m = build(a.imgsz, weights=None); m.load_state_dict(torch.load(a.val_only, map_location='cpu')['model']); m.to(dev)
        dl = DataLoader(YoloDet(list_images(a.data, a.split), False), batch_size=4, num_workers=a.workers, collate_fn=collate)
        m50, m5095 = evaluate(m, dl, dev)
        print(f'{a.split}: mAP50 {m50:.3f} mAP50-95 {m5095:.3f}')
        if a.out:
            import json
            json.dump({'map50': round(m50, 3), 'map50_95': round(m5095, 3)}, open(a.out, 'w'))
        return

    if (RUN / 'done.txt').exists():  # chạy lại chuỗi sau khi đã xong: không ghi đè kết quả
        print('đã train xong', RUN, flush=True)
        return
    (RUN / 'weights').mkdir(parents=True, exist_ok=True)
    tr = YoloDet(list_images(a.data, 'train'), True)
    va = YoloDet(list_images(a.data, 'val'), False)
    print(len(tr), 'ảnh train,', len(va), 'ảnh val', flush=True)
    dl_tr = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, collate_fn=collate,
                       persistent_workers=True, drop_last=True)
    dl_va = DataLoader(va, batch_size=4, num_workers=a.workers, collate_fn=collate)
    m = build(a.imgsz).to(dev)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=1e-4)
    total = a.epochs * len(dl_tr); warm = min(1000, len(dl_tr))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler('cuda')
    start, best, log = 0, -1.0, RUN / 'results.csv'
    if (RUN / 'weights/last.pt').exists():
        ck = torch.load(RUN / 'weights/last.pt', map_location='cpu')
        m.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        scaler.load_state_dict(ck['scaler']); start, best = ck['epoch'] + 1, ck['best']
        print('train tiếp từ epoch', start + 1, flush=True)
    t0 = time.time()
    for ep in range(start, a.epochs):
        m.train(); run_loss, n = 0.0, 0; te = time.time()
        for it, (ims, tg) in enumerate(dl_tr):
            ims = [x.to(dev, non_blocking=True) for x in ims]
            tg = [{'boxes': t['boxes'].to(dev), 'labels': t['labels'].to(dev)} for t in tg]
            with torch.autocast('cuda', dtype=torch.float16):
                loss = sum(m(ims, tg).values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            run_loss += loss.item(); n += 1
            if it % 100 == 0:
                el = time.time() - te
                print(f'epoch {ep + 1}/{a.epochs} bước {it}/{len(dl_tr)} loss {run_loss / n:.3f} '
                      f'lr {opt.param_groups[0]["lr"]:.5f} {el / max(1, it):.3f}s/bước '
                      f'vram {torch.cuda.max_memory_allocated() / 2**30:.2f}G', flush=True)
            if a.max_iters and it + 1 >= a.max_iters:
                print('dừng thử'); return
        m50, m5095 = evaluate(m, dl_va, dev)
        is_best = m5095 > best; best = max(best, m5095)
        state = {'model': m.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                 'scaler': scaler.state_dict(), 'epoch': ep, 'best': best}
        torch.save(state, RUN / 'weights/last.pt')
        if is_best:
            torch.save({'model': m.state_dict(), 'epoch': ep}, RUN / 'weights/best.pt')
        new = not log.exists()
        with open(log, 'a', newline='') as f:
            w = csv.writer(f)
            if new:
                w.writerow(['epoch', 'train_loss', 'val_mAP50', 'val_mAP50-95', 'phut'])
            w.writerow([ep + 1, round(run_loss / n, 4), round(m50, 4), round(m5095, 4), round((time.time() - te) / 60, 1)])
        print(f'== epoch {ep + 1}: loss {run_loss / n:.3f} val mAP50 {m50:.3f} mAP50-95 {m5095:.3f}'
              f'{" (tốt nhất)" if is_best else ""}', flush=True)
    (RUN / 'done.txt').write_text(f'{(time.time() - t0) / 3600:.2f} giờ\n', encoding='utf-8')
    print('xong', flush=True)


if __name__ == '__main__':
    main()
