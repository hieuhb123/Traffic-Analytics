"""Hình cho báo cáo ở cấu hình chính (ảnh 1280 px), chỉ đọc số liệu đã lưu, không chạy lại mô hình.

Đầu vào: outputs/arch_compare.json, outputs/other_archs.json (script 25, 27)
Ra (ds_project/outputs/):
  fig_perclass_miss_1280.png  bỏ sót theo lớp của 6 mô hình, ảnh 1280 px
  fig_speed_miss_sizes.png    tốc độ - bỏ sót ở ảnh 640 px và 1280 px
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'outputs'
TEXT, TEXT2, GRID, AXIS, GRAY, BLUE = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#a8a8a8', '#257de0'
SEL = 'YOLO26s'
FRCNN = 'Faster R-CNN MobileNetV3-FPN (fine-tune)'
NAMES = ['YOLO26n', 'YOLOv8s', 'YOLO11s', 'YOLO26s', 'Faster R-CNN MBv3', 'RT-DETR-l']
CLS = [('car', 'ô tô'), ('motorcycle', 'xe máy'), ('truck', 'xe tải'), ('bus', 'xe buýt')]
A = json.load(open(OUT / 'arch_compare.json', encoding='utf-8'))['ket_qua']
O = json.load(open(OUT / 'other_archs.json', encoding='utf-8'))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': AXIS,
                     'axes.labelcolor': TEXT2, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
                     'axes.spines.top': False, 'axes.spines.right': False})


def result(n, sz):
    if 'R-CNN' in n:
        return O[FRCNN]['imgsz'][sz]['nguong']['0.35']
    return A[f'ft|{n}']['imgsz'][sz]['tat_ca']


def fps(n, sz):
    return O[FRCNN if 'R-CNN' in n else f'{n} (fine-tune)']['imgsz'][sz]['fps']


def color(n):
    return BLUE if n == SEL else GRAY


def perclass():
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.2), sharey=True)
    names = NAMES[::-1]
    for ax, (c, vi) in zip(axes, CLS):
        vals = [result(n, '1280')[c]['bo_sot_%'] for n in names]
        ax.barh(range(len(vals)), vals, color=[color(n) for n in names], height=0.62)
        for i, v in enumerate(vals):
            ax.text(v + 1, i, f'{v:.1f}', va='center', fontsize=7.5, color=TEXT if names[i] == SEL else TEXT2,
                    fontweight='bold' if names[i] == SEL else 'normal')
        ax.set_title(vi, loc='left', color=TEXT, fontsize=10)
        ax.set_xlim(0, 65); ax.grid(color=GRID, lw=0.8, axis='x'); ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(names)
    for t, n in zip(axes[0].get_yticklabels(), names):
        if n == SEL:
            t.set_fontweight('bold'); t.set_color(TEXT)
    fig.supxlabel('Bỏ sót (%), ảnh 1280 px, ngưỡng 0.35', fontsize=9, color=TEXT2)
    fig.tight_layout(); fig.savefig(OUT / 'fig_perclass_miss_1280.png', dpi=200); plt.close(fig)


def speed():
    """Hai ô cạnh nhau, chung trục: cùng mô hình ở ảnh 640 và ảnh 1280."""
    off = {('640', 'YOLO26n'): (-8, 6, 'right'), ('640', 'YOLOv8s'): (-9, 1, 'right'), ('640', 'YOLO11s'): (8, 3, 'left'),
           ('640', 'YOLO26s'): (-8, -8, 'right'), ('1280', 'YOLO26n'): (0, 10, 'center'), ('1280', 'YOLOv8s'): (-8, 3, 'right'),
           ('1280', 'YOLO11s'): (6, -9, 'left'), ('1280', 'YOLO26s'): (8, 5, 'left')}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, sz in zip(axes, ('640', '1280')):
        ax.axvspan(0, 30, color='#f3f3f3', zorder=0); ax.axvline(30, color=AXIS, lw=1, ls='--')
        for n in NAMES:
            x, y = fps(n, sz), result(n, sz)['all']['bo_sot_%']
            ax.scatter([x], [y], s=70 if n == SEL else 50, color=color(n), edgecolor='white', linewidth=1.5, zorder=3)
            dx, dy, ha = off.get((sz, n), (8, 0, 'left'))
            ax.annotate(n, (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center', fontsize=8,
                        color=TEXT if n == SEL else TEXT2, fontweight='bold' if n == SEL else 'normal')
        ax.set_xlim(0, 145); ax.set_ylim(0, 56)
        ax.set_title(f'Ảnh {sz} px', loc='left', color=TEXT, fontsize=10)
        ax.set_xlabel('Tốc độ (khung/giây)'); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    axes[0].set_ylabel('Bỏ sót, gộp 4 lớp (%)')
    fig.tight_layout(); fig.savefig(OUT / 'fig_speed_miss_sizes.png', dpi=200); plt.close(fig)


if __name__ == '__main__':
    perclass(); speed()
    print('ghi fig_perclass_miss_1280.png, fig_speed_miss_sizes.png')
