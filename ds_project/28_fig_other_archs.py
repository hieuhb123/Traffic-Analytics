"""Hình: đường bỏ sót – báo sai qua các ngưỡng tin cậy của các mô hình đã fine-tune (tập đánh giá 2).

Chỉ vẽ mô hình đã fine-tune, cộng một mốc không fine-tune (YOLO26s COCO, nét đứt). Đọc
ds_project/outputs/other_archs.json (script 27). Mỗi đường: ngưỡng 0.2 -> 0.5, điểm to là ngưỡng 0.35.
FPS trên nhãn lấy từ lần đo lúc GPU rảnh (arch_compare.json / other_archs.json, bản COCO cùng kiến trúc).
Ra: ds_project/outputs/fig_other_archs.png
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ds_project/outputs'
TEXT, TEXT2, GRAY, GRID = '#191919', '#666666', '#a8a8a8', '#e6e6e6'
SEL, BASE = 'YOLO26s (fine-tune)', 'YOLO26s (COCO)'
COLOR = {SEL: '#257de0'}
SHORT = {SEL: 'YOLO26s', BASE: 'YOLO26s COCO (không fine-tune)', 'YOLOv8s (fine-tune)': 'YOLOv8s',
         'YOLO11s (fine-tune)': 'YOLO11s', 'YOLO26n (fine-tune)': 'YOLO26n',
         'Faster R-CNN MobileNetV3-FPN (fine-tune)': 'Faster R-CNN MobileNetV3', 'RT-DETR-l (fine-tune)': 'RT-DETR-l'}
# vị trí nhãn so với điểm ngưỡng 0.35: (dx, dy, căn lề), đơn vị điểm; nhãn có mũi tên khi đặt xa điểm
OFF = {
    ('640', BASE): (8, 2, 'left'), ('640', SEL): (-10, -14, 'right'), ('640', 'YOLOv8s (fine-tune)'): (-25, -62, 'right'),
    ('640', 'YOLO11s (fine-tune)'): (40, 22, 'left'), ('640', 'YOLO26n (fine-tune)'): (40, 30, 'left'),
    ('640', 'Faster R-CNN MobileNetV3-FPN (fine-tune)'): (8, 4, 'left'), ('640', 'RT-DETR-l (fine-tune)'): (8, 6, 'left'),
    ('1280', BASE): (8, 2, 'left'), ('1280', SEL): (-10, -16, 'right'), ('1280', 'YOLOv8s (fine-tune)'): (50, -45, 'left'),
    ('1280', 'YOLO11s (fine-tune)'): (-40, -40, 'right'), ('1280', 'YOLO26n (fine-tune)'): (-30, 40, 'right'),
    ('1280', 'Faster R-CNN MobileNetV3-FPN (fine-tune)'): (8, 4, 'left'), ('1280', 'RT-DETR-l (fine-tune)'): (40, 30, 'left'),
}
ARROW_MIN = 25  # khoảng cách (điểm) từ đó vẽ mũi tên


def fps_of(name, sz, other, arch):
    base = name.replace(' (fine-tune)', '').replace(' (COCO)', '')
    if base in other and sz in other[base]['imgsz']:
        return other[base]['imgsz'][sz]['fps']
    c = arch.get(f'coco|{base}')
    return c['imgsz'][sz]['toc_do']['fps'] if c else other[name]['imgsz'][sz]['fps']


def main():
    res = json.load(open(OUT / 'other_archs.json', encoding='utf-8'))
    arch = json.load(open(OUT / 'arch_compare.json', encoding='utf-8'))['ket_qua']
    names = [n for n in res if n == BASE or n.endswith('(fine-tune)')]
    names.sort(key=lambda n: n == SEL)  # vẽ YOLO26s sau cùng (nằm trên)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': GRAY,
                         'axes.labelcolor': TEXT2, 'xtick.color': TEXT2, 'ytick.color': TEXT2})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, sz in zip(axes, ('640', '1280')):
        for name in names:
            d = res[name]['imgsz'][sz]
            ths = sorted(d['nguong'], key=float)
            xs = [d['nguong'][t]['all']['bao_sai_%'] for t in ths]
            ys = [d['nguong'][t]['all']['bo_sot_%'] for t in ths]
            c = COLOR.get(name, GRAY)
            z = 4 if name == SEL else 2
            ax.plot(xs, ys, color=c, lw=2, zorder=z, ls='--' if name == BASE else '-', solid_capstyle='round')
            ax.scatter(xs, ys, s=14, color=c, zorder=z, edgecolor='white', linewidth=0.8)
            k = ths.index('0.35')
            ax.scatter([xs[k]], [ys[k]], s=60, color=c, zorder=z + 1, edgecolor='white', linewidth=1.5)
            dx, dy, ha = OFF.get((sz, name), (8, 4, 'left'))
            ax.annotate(f'{SHORT[name]} · {fps_of(name, sz, res, arch):.0f} FPS', (xs[k], ys[k]), xytext=(dx, dy),
                        textcoords='offset points', ha=ha, fontsize=8, zorder=6,
                        color=TEXT if name == SEL else TEXT2, fontweight='bold' if name == SEL else 'normal',
                        arrowprops=dict(arrowstyle='-', color=GRAY, lw=0.8) if abs(dx) + abs(dy) >= ARROW_MIN else None)
        ax.set_title(f'Ảnh {sz}', color=TEXT, fontsize=10, loc='left')
        ax.set_xlabel('Báo sai (%)')
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_xlim(0, 60); ax.set_ylim(0, 75)
    axes[0].set_ylabel('Bỏ sót (%)')
    fig.text(0.01, 0.01, 'Mỗi đường: ngưỡng tin cậy 0.2 → 0.5; điểm to: ngưỡng 0.35. Góc trái dưới là tốt. '
             'Nét đứt: mốc không fine-tune. FPS đo trên RTX 3050 Laptop, batch 1.', fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / 'fig_other_archs.png', dpi=200)
    print('ghi', OUT / 'fig_other_archs.png')


if __name__ == '__main__':
    main()
