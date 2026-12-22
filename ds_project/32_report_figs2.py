"""Thêm hình số liệu cho báo cáo (so sánh 6 mô hình đã fine-tune, ảnh 1280, ngưỡng 0.35).

Đầu vào: outputs/arch_compare.json, other_archs.json, per_camera.json, qual_preds.json (script 25, 27, 31),
         runs/arch_*/results.csv (đường huấn luyện), data_video_eval2 (ảnh + nhãn tay của tập đánh giá).
Ra (ds_project/outputs/):
  fig_speed_miss.png     tốc độ - bỏ sót
  fig_perclass_miss.png  bỏ sót theo lớp
  fig_train_curves.png   mAP val theo epoch và theo giờ huấn luyện
  fig_per_camera.png     bỏ sót theo từng camera
  fig_eval_set.png       số xe theo camera và lớp trong tập đánh giá
  fig_qualitative.jpg    một khung: nhãn tay và 3 mô hình
"""
import csv, importlib.util, json
from collections import defaultdict
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ds_project/outputs'
WORK = ROOT / 'data_video_eval2'
spec = importlib.util.spec_from_file_location('ev', ROOT / 'ds_project/11_video_frame_eval.py')
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)

TEXT, TEXT2, GRID, AXIS, GRAY = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#a8a8a8'
BLUE = '#257de0'
# 4 lớp: các ô đầu của bảng màu phân loại (thứ tự cố định), dùng chung cho mọi hình theo lớp
CLS_COLOR = {'motorcycle': '#257de0', 'car': '#f47230', 'truck': '#00b894', 'bus': '#f2a600'}
CLS_VI = {'car': 'ô tô', 'motorcycle': 'xe máy', 'truck': 'xe tải', 'bus': 'xe buýt'}
# tên trong per_camera.json -> tên hiển thị, theo thứ tự trong bảng 4
MODELS = {'YOLO26n (fine-tune)': 'YOLO26n', 'YOLOv8s (fine-tune)': 'YOLOv8s', 'YOLO11s (fine-tune)': 'YOLO11s',
          'YOLO26s (fine-tune)': 'YOLO26s', 'Faster R-CNN MobileNetV3-FPN (fine-tune)': 'Faster R-CNN MBv3',
          'RT-DETR-l (fine-tune)': 'RT-DETR-l'}
SEL = 'YOLO26s'
RUNS = {'YOLO26n': 'arch_yolo26n', 'YOLOv8s': 'arch_yolov8s', 'YOLO11s': 'arch_yolo11s', 'YOLO26s': 'arch_yolo26s',
        'Faster R-CNN MBv3': 'arch_frcnn_mbv3', 'RT-DETR-l': 'arch_rtdetr-l'}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': AXIS,
                     'axes.labelcolor': TEXT2, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
                     'axes.spines.top': False, 'axes.spines.right': False})


def color(name):
    return BLUE if name == SEL else GRAY


def style(ax, axis='both'):
    ax.grid(color=GRID, lw=0.8, axis=axis); ax.set_axisbelow(True)


def load():
    per = json.load(open(OUT / 'per_camera.json', encoding='utf-8'))
    A = json.load(open(OUT / 'arch_compare.json', encoding='utf-8'))['ket_qua']
    O = json.load(open(OUT / 'other_archs.json', encoding='utf-8'))
    fps = {d: (O['Faster R-CNN MobileNetV3-FPN']['imgsz']['1280']['fps'] if 'R-CNN' in d
               else A[f'coco|{d}']['imgsz']['1280']['toc_do']['fps']) for d in MODELS.values()}
    return per, fps


def rate(per_model, num, den, cls=None, cams=None):
    n = d = 0
    for c, dd in per_model.items():
        if cams and c not in cams:
            continue
        for k, s in dd.items():
            if cls is None or k == cls:
                n += s[num]; d += s[den]
    return 100 * n / d if d else float('nan')


def fig_speed_miss(per, fps):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.axvspan(0, 30, color='#f3f3f3', zorder=0)
    ax.axvline(30, color=AXIS, lw=1, ls='--')
    ax.text(29, 11, 'dưới 30 khung/giây:\nkhông đạt thời gian thực', ha='right', va='bottom', fontsize=8, color=TEXT2)
    off = {'YOLO26n': (0, 9, 'center'), 'YOLOv8s': (-8, -12, 'right'), 'YOLO11s': (8, -10, 'left'),
           'YOLO26s': (8, 4, 'left'), 'Faster R-CNN MBv3': (8, 0, 'left'), 'RT-DETR-l': (8, 0, 'left')}
    for k, d in MODELS.items():
        x, y = fps[d], rate(per[k], 'bo_sot', 'gt')
        ax.scatter([x], [y], s=70 if d == SEL else 50, color=color(d), edgecolor='white', linewidth=1.5, zorder=3)
        dx, dy, ha = off[d]
        ax.annotate(f'{d}  ({y:.1f} %, {x:.0f} FPS)', (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha,
                    va='center', fontsize=8, color=TEXT if d == SEL else TEXT2,
                    fontweight='bold' if d == SEL else 'normal')
    ax.set_xlim(0, 100); ax.set_ylim(10, 42)
    ax.set_xlabel('Tốc độ ở ảnh 1280 (khung/giây) — càng phải càng nhanh')
    ax.set_ylabel('Bỏ sót, gộp 4 lớp (%) — càng thấp càng tốt')
    style(ax)
    fig.tight_layout(); fig.savefig(OUT / 'fig_speed_miss.png', dpi=200); plt.close(fig)


def fig_perclass_miss(per):
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.2), sharey=True)
    names = list(MODELS.values())[::-1]
    keys = list(MODELS)[::-1]
    for ax, cls in zip(axes, ['car', 'motorcycle', 'truck', 'bus']):
        vals = [rate(per[k], 'bo_sot', 'gt', cls) for k in keys]
        ax.barh(range(len(vals)), vals, color=[color(n) for n in names], height=0.62)
        for i, v in enumerate(vals):
            ax.text(v + 1, i, f'{v:.1f}', va='center', fontsize=7.5, color=TEXT if names[i] == SEL else TEXT2,
                    fontweight='bold' if names[i] == SEL else 'normal')
        ax.set_title(CLS_VI[cls], loc='left', color=TEXT, fontsize=10)
        ax.set_xlim(0, 65); style(ax, 'x')
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(names)
    for t, n in zip(axes[0].get_yticklabels(), names):
        if n == SEL:
            t.set_fontweight('bold'); t.set_color(TEXT)
    fig.supxlabel('Bỏ sót (%), ảnh 1280, ngưỡng 0.35', fontsize=9, color=TEXT2)
    fig.tight_layout(); fig.savefig(OUT / 'fig_perclass_miss.png', dpi=200); plt.close(fig)


def read_curve(d):
    rows = list(csv.DictReader(open(ROOT / 'runs' / RUNS[d] / 'results.csv', encoding='utf-8')))
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    ep = [int(float(r['epoch'])) for r in rows]
    if 'val_mAP50-95' in rows[0]:  # Faster R-CNN (script 30): phút mỗi epoch
        m = [float(r['val_mAP50-95']) for r in rows]
        h, t = [], 0
        for r in rows:
            t += float(r['phut']) / 60; h.append(t)
    else:  # Ultralytics: thời gian cộng dồn (giây)
        m = [float(r['metrics/mAP50-95(B)']) for r in rows]
        h = [float(r['time']) / 3600 for r in rows]
    return ep, h, m


def fig_train_curves():
    """Trái: mAP val theo epoch (các mô hình Ultralytics, cùng cách tính). Phải: tổng giờ huấn luyện."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={'width_ratios': [1.6, 1]})
    ends = []
    for d in MODELS.values():
        ep, h, m = read_curve(d)
        if 'R-CNN' not in d:
            ax.plot(ep, m, color=color(d), lw=2.4 if d == SEL else 1.6, zorder=3 if d == SEL else 2)
            best = max(range(len(m)), key=m.__getitem__)
            ax.scatter([ep[best]], [m[best]], s=22, color=color(d), zorder=4, edgecolor='white')
            ends.append([m[-1], ep[-1], m[-1], d])
    ends.sort()  # đẩy nhãn cuối đường cho khỏi chồng nhau
    for k in range(1, len(ends)):
        ends[k][2] = max(ends[k][2], ends[k - 1][2] + 0.014)
    for y0, x, y, d in ends:
        ax.annotate(d, (x, y0), xytext=(x + 0.6, y), textcoords='data', va='center', fontsize=7.5,
                    color=TEXT if d == SEL else TEXT2, fontweight='bold' if d == SEL else 'normal')
    ax.set_xlim(0, 33); ax.set_xlabel('Epoch'); ax.set_ylabel('mAP@50–95 trên tập val')
    ax.set_title('mAP trên tập val theo epoch (chấm: checkpoint được giữ)', loc='left', color=TEXT, fontsize=10)
    style(ax)
    names = list(MODELS.values())
    hours = [read_curve(d)[1][-1] for d in names]
    bx.barh(range(len(names))[::-1], hours, color=[color(d) for d in names], height=0.62)
    for i, (d, v) in enumerate(zip(names, hours)):
        bx.text(v + 0.15, len(names) - 1 - i, f'{v:.1f} giờ', va='center', fontsize=7.5,
                color=TEXT if d == SEL else TEXT2, fontweight='bold' if d == SEL else 'normal')
    bx.set_yticks(range(len(names))[::-1]); bx.set_yticklabels(names); bx.tick_params(axis='y', length=0)
    bx.set_xlim(0, 13); bx.set_xlabel('Giờ')
    bx.set_title('Tổng thời gian huấn luyện', loc='left', color=TEXT, fontsize=10)
    style(bx, 'x')
    fig.tight_layout(); fig.savefig(OUT / 'fig_train_curves.png', dpi=200); plt.close(fig)


def fig_per_camera(per):
    ref = per['YOLO26s (fine-tune)']
    cams = sorted(ref, key=lambda c: rate(ref, 'bo_sot', 'gt', cams={c}))
    n = {c: sum(s['gt'] for s in ref[c].values()) for c in cams}
    ids = cam_ids()
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    others = ['YOLO26n (fine-tune)', 'YOLOv8s (fine-tune)', 'YOLO11s (fine-tune)']
    for i, c in enumerate(cams):
        vs = [rate(per[k], 'bo_sot', 'gt', cams={c}) for k in others]
        ax.plot([min(vs), max(vs)], [i, i], color=GRAY, lw=3, solid_capstyle='round', zorder=1)
        ax.scatter(vs, [i] * 3, s=16, color=GRAY, zorder=2)
        ax.scatter([rate(ref, 'bo_sot', 'gt', cams={c})], [i], s=40, color=BLUE, edgecolor='white', linewidth=1.2,
                   zorder=3)
    ax.set_yticks(range(len(cams)))
    ax.set_yticklabels([f'{ids[c]}  ({n[c]} xe)' for c in cams], fontsize=7.5)
    ax.tick_params(axis='y', length=0)
    tot = rate(ref, 'bo_sot', 'gt')
    ax.axvline(tot, color=BLUE, lw=1, ls='--')
    ax.text(tot + 0.8, len(cams) - 0.3, f'YOLO26s gộp: {tot:.1f} %', color=BLUE, fontsize=8, va='top')
    ax.scatter([], [], s=40, color=BLUE, label='YOLO26s')
    ax.plot([], [], color=GRAY, lw=3, marker='o', ms=4, label='YOLO26n, YOLOv8s, YOLO11s (khoảng)')
    ax.legend(loc='lower right', frameon=False, fontsize=8)
    ax.set_xlabel('Bỏ sót theo camera (%), ảnh 1280'); ax.set_xlim(0, 102)
    style(ax, 'x')
    fig.tight_layout(); fig.savefig(OUT / 'fig_per_camera.png', dpi=200); plt.close(fig)


def eval_counts():
    cnt = defaultdict(lambda: defaultdict(int))
    for p in (WORK / 'labels_gt').glob('*.txt'):
        if not (WORK / 'images' / f'{p.stem}.jpg').exists():
            continue
        cam = p.stem.rsplit('_f', 1)[0]
        h = cv2.imread(str(WORK / 'images' / f'{p.stem}.jpg')).shape[0]
        for line in p.read_text().split('\n'):
            if line.strip() and float(line.split()[4]) * h >= 12:  # như bộ chấm: bỏ xe cao dưới 12 px
                cnt[cam][ev.GT_NAMES[int(line.split()[0])]] += 1
    return cnt


def cam_ids():
    """Mã iHanoi (C095_12) -> 'Cam k', đánh số theo số xe giảm dần; ghi bảng đối chiếu cho phụ lục báo cáo."""
    cnt = eval_counts()
    order = sorted(cnt, key=lambda c: -sum(cnt[c].values()))
    ids = {c: f'Cam {i}' for i, c in enumerate(order, 1)}
    L = [r'\begin{table}[H]', r'\centering', r'\caption{Đối chiếu tên camera trong báo cáo với mã camera '
         r'của hệ thống iHanoi (tập đánh giá; đánh số theo số xe giảm dần).}', r'\label{tab:cams}', r'\footnotesize',
         r'\begin{tabular}{@{}llr@{\hspace{2em}}llr@{\hspace{2em}}llr@{}}', r'\toprule',
         ' & '.join([r'\textbf{Tên} & \textbf{Mã iHanoi} & \textbf{Số xe}'] * 3) + r' \\', r'\midrule']
    rows = [(ids[c], c.replace('_', '.'), sum(cnt[c].values())) for c in order]
    k = -(-len(rows) // 3)
    for i in range(k):
        cells = []
        for j in range(3):
            cells += [str(x) for x in rows[i + j * k]] if i + j * k < len(rows) else ['', '', '']
        L.append(' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (ROOT / 'ds_project/report/tab_cams.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')
    return ids


def fig_eval_set():
    cnt = eval_counts()
    ids = cam_ids()
    cams = sorted(cnt, key=lambda c: sum(cnt[c].values()))
    order = ['motorcycle', 'car', 'truck', 'bus']
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    left = [0] * len(cams)
    for cls in order:
        v = [cnt[c][cls] for c in cams]
        ax.barh(range(len(cams)), v, left=left, color=CLS_COLOR[cls], height=0.7, edgecolor='white', linewidth=1,
                label=CLS_VI[cls])
        left = [a + b for a, b in zip(left, v)]
    for i, t in enumerate(left):
        ax.text(t + 4, i, str(t), va='center', fontsize=7.5, color=TEXT2)
    ax.set_yticks(range(len(cams))); ax.set_yticklabels([ids[c] for c in cams], fontsize=7.5)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Số xe có nhãn trong tập đánh giá')
    ax.legend(loc='lower right', frameon=False, fontsize=8, title='Lớp', title_fontsize=8)
    style(ax, 'x')
    fig.tight_layout(); fig.savefig(OUT / 'fig_eval_set.png', dpi=200); plt.close(fig)


def draw(ax, img, boxes, title):
    ax.imshow(img[:, :, ::-1]); ax.set_axis_off()
    for c, x1, y1, x2, y2 in boxes:
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=1.1,
                                   edgecolor=CLS_COLOR[ev.GT_NAMES[c]]))
    ax.set_title(title, loc='left', fontsize=9, color=TEXT)


def fig_qualitative(frame=None):
    qp = json.load(open(OUT / 'qual_preds.json', encoding='utf-8'))
    frame = frame or next(iter(qp))  # khung có nhiều xe nhất (thứ tự trong script 31)
    p = WORK / 'images' / f'{frame}.jpg'
    img = cv2.imread(str(p)); h, w = img.shape[:2]
    gt = ev.read_yolo(WORK / 'labels_gt' / f'{frame}.txt', w, h)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2))
    n_gt = sum(1 for g in gt if g[4] - g[2] >= 12)  # bộ chấm bỏ qua xe cao dưới 12 px
    draw(axes[0, 0], img, [g[:5] for g in gt], f'Nhãn tay: {n_gt} xe')
    for ax, k in zip(axes.flat[1:], ['YOLO26s (fine-tune)', 'Faster R-CNN MobileNetV3-FPN (fine-tune)',
                                      'RT-DETR-l (fine-tune)']):
        pr = [b[:5] for b in qp[frame][k]]
        st = defaultdict(lambda: defaultdict(int))
        ev.evaluate_frame(gt, pr, '4cls', st)
        miss = sum(s['bo_sot'] for s in st.values()); fp = sum(s['bao_sai'] + s['nhan_sai_lop'] for s in st.values())
        draw(ax, img, pr, f'{MODELS[k]}: bỏ sót {miss}/{sum(s["gt"] for s in st.values())} xe, {fp} khung báo sai')
    for cls in ['motorcycle', 'car', 'truck', 'bus']:
        axes[0, 0].plot([], [], color=CLS_COLOR[cls], lw=2, label=CLS_VI[cls])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.96, bottom=0.06, wspace=0.02, hspace=0.12)
    fig.savefig(OUT / 'fig_qualitative.jpg', dpi=200); plt.close(fig)
    print('khung minh hoạ:', frame, '=', cam_ids()[frame.rsplit('_f', 1)[0]])


def main():
    per, fps = load()
    fig_speed_miss(per, fps)
    fig_perclass_miss(per)
    fig_train_curves()
    fig_per_camera(per)
    fig_eval_set()
    fig_qualitative()
    print('xong')


if __name__ == '__main__':
    main()
