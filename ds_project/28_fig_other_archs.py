"""Hình: đường bỏ sót – báo sai qua các ngưỡng tin cậy, các họ mô hình khác so với YOLO26s (tập đánh giá 2).

Đọc ds_project/outputs/other_archs.json (script 27). Mỗi đường là một mô hình, các điểm là ngưỡng 0.2 -> 0.5,
điểm to là ngưỡng 0.35 dùng trong toàn báo cáo. Góc trái dưới là tốt. Tên kèm FPS đo trên RTX 3050.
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
HL = {'YOLO26s (COCO)': '#257de0', 'YOLO26s (fine-tune)': '#f47230'}
SHORT = {'Faster R-CNN R50-FPN v2': 'Faster R-CNN R50', 'Faster R-CNN MobileNetV3-FPN': 'Faster R-CNN\nMobileNetV3',
         'RetinaNet R50-FPN v2': 'RetinaNet R50', 'FCOS R50-FPN': 'FCOS R50', 'SSD300 VGG16': 'SSD300 (ảnh 300)',
         'SSDlite320 MobileNetV3': 'SSDlite (ảnh 320)', 'YOLO26s (COCO)': 'YOLO26s COCO',
         'YOLO26s (fine-tune)': 'YOLO26s fine-tune',
         'Faster R-CNN MobileNetV3-FPN (fine-tune)': 'Faster R-CNN\nMobileNetV3 fine-tune'}
# vị trí nhãn (điểm, so với điểm ngưỡng 0.35) để không đè nhau; mặc định (6, 4)
OFF = {('640', 'Faster R-CNN MobileNetV3-FPN'): (6, 6, 'left'), ('640', 'FCOS R50-FPN'): (8, 4, 'left'),
       ('1280', 'Faster R-CNN MobileNetV3-FPN'): (6, 6, 'left'), ('1280', 'RetinaNet R50-FPN v2'): (30, 45, 'left'),
       ('1280', 'YOLO26s (fine-tune)'): (-8, -16, 'right'), ('1280', 'Faster R-CNN R50-FPN v2'): (4, -15, 'left'),
       ('1280', 'FCOS R50-FPN'): (-10, 40, 'right'), ('1280', 'YOLO26s (COCO)'): (8, 2, 'left')}
OFF.update({('640', 'Faster R-CNN MobileNetV3-FPN (fine-tune)'): (30, -125, 'left'),
            ('1280', 'Faster R-CNN MobileNetV3-FPN (fine-tune)'): (30, -62, 'left')})
ARROW = {('1280', 'Faster R-CNN MobileNetV3-FPN (fine-tune)'), ('640', 'Faster R-CNN MobileNetV3-FPN (fine-tune)'), ('1280', 'FCOS R50-FPN'), ('1280', 'RetinaNet R50-FPN v2')}


def main():
    res = json.load(open(OUT / 'other_archs.json', encoding='utf-8'))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': GRAY,
                         'axes.labelcolor': TEXT2, 'xtick.color': TEXT2, 'ytick.color': TEXT2})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, panel in zip(axes, ('640', '1280')):
        for name, r in res.items():
            sz = panel if panel in r['imgsz'] else (next(iter(r['imgsz'])) if panel == '640' and len(r['imgsz']) == 1 else None)
            if sz is None:
                continue
            d = r['imgsz'][sz]
            ths = sorted(d['nguong'], key=float)
            xs = [d['nguong'][t]['all']['bao_sai_%'] for t in ths]
            ys = [d['nguong'][t]['all']['bo_sot_%'] for t in ths]
            c = HL.get(name, '#555555' if 'fine-tune' in name else GRAY)
            z = 3 if name in HL else 2
            ax.plot(xs, ys, clip_on=True, color=c, lw=2, zorder=z, solid_capstyle='round')
            ax.scatter(xs, ys, s=14, color=c, zorder=z, edgecolor='white', linewidth=0.8)
            k = ths.index('0.35')
            ax.scatter([xs[k]], [ys[k]], s=60, color=c, zorder=z + 1, edgecolor='white', linewidth=1.5)
            base = name.replace(' (fine-tune)', '')  # cùng kiến trúc -> FPS lấy theo bản COCO đo lúc máy ổn định
            fps = res[base]['imgsz'][sz]['fps'] if base != name and base in res else d['fps']
            ax.annotate(f"{SHORT[name]} · {fps:.0f} FPS", (xs[k], ys[k]), xytext=OFF.get((panel, name), (6, 4, 'left'))[:2], textcoords='offset points',
                        ha=OFF.get((panel, name), (6, 4, 'left'))[2],
                        arrowprops=dict(arrowstyle='-', color=GRAY, lw=0.8) if (panel, name) in ARROW else None,
                        fontsize=8, color=TEXT if name in HL else TEXT2, fontweight='bold' if name in HL else 'normal',
                        zorder=5)
        ax.set_title(f'Ảnh {panel}' + (' (SSD ở kích thước cố định)' if panel == '640' else ''), color=TEXT, fontsize=10,
                     loc='left')
        ax.set_xlabel('Báo sai (%)')
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_xlim(0, 70); ax.set_ylim(0, 100)
    axes[0].set_ylabel('Bỏ sót (%)')
    fig.text(0.01, 0.01, 'Mỗi đường: ngưỡng tin cậy 0.2 → 0.5; điểm to: ngưỡng 0.35. Góc trái dưới là tốt. '
             'FPS đo trên RTX 3050 Laptop, batch 1.', fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / 'fig_other_archs.png', dpi=200)
    print('ghi', OUT / 'fig_other_archs.png')


if __name__ == '__main__':
    main()
