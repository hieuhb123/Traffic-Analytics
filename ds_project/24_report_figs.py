"""Vẽ hình cho báo cáo từ kết quả đã có (không chạy lại model).

Đầu vào : ds_project/outputs/hn_vs_mix.json, <data>/data_hn_cams/report.json, ảnh kiểm tra nhãn
Đầu ra  : ds_project/outputs/fig_hn_vs_mix.png, fig_hn_dataset.png, fig_hn_label_sample.jpg

Chạy: .venv/Scripts/python.exe ds_project/24_report_figs.py [--data C:/traffic_data]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ds_project/outputs'
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600']   # thứ tự cố định
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
CLS = [('car', 'ô tô'), ('motorcycle', 'xe máy'), ('truck', 'xe tải'), ('bus', 'xe buýt')]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': TEXT,
                     'axes.labelcolor': TEXT2, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
                     'axes.edgecolor': '#bdbdbd'})


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_hn_vs_mix():
    d = json.load(open(OUT / 'hn_vs_mix.json', encoding='utf-8'))
    allv = {m: v['tat_ca'] for m, v in d['ket_qua'].items()}
    models = [('coco yolo26s 640', 'COCO YOLO26s (640)'), ('model trộn 640', 'Model trộn (640)'),
              ('model HN 640', 'Model HN (640)'), ('coco yolo26x 1280 (model thầy)', 'YOLO26x thầy (1280)')]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for ax, key, title in [(axes[0], 'bo_sot_%', 'Bỏ sót (% xe thật)'), (axes[1], 'bao_sai_%', 'Báo sai (% box của model)')]:
        w = 0.19
        for i, (mk, lab) in enumerate(models):
            vals = [allv[mk][c][key] for c, _ in CLS]
            xs = [j + (i - 1.5) * (w + 0.015) for j in range(4)]
            ax.bar(xs, vals, w, color=SERIES[i], label=lab, edgecolor='white', linewidth=1)
        ax.set_xticks(range(4), [v for _, v in CLS])
        ax.set_title(title, fontsize=11, loc='left', color=TEXT)
        ax.set_ylim(0, 75)
        style(ax)
    axes[0].legend(frameon=False, fontsize=9, ncol=2, loc='upper left')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_hn_vs_mix.png', dpi=200)
    plt.close(fig)


def fig_hn_dataset(data):
    r = json.load(open(Path(data) / 'data_hn_cams/report.json', encoding='utf-8'))
    per = sorted(r['anh_moi_cam'].values(), reverse=True)
    names = {'mo': 'mờ / nhòe', 'trung': 'trùng gần như y hệt', 'loi_giai_ma': 'lỗi giải mã',
             'man_xanh': 'màn hình xanh', 'man_xam': 'màn hình xám', 'khong_xe_bo': 'không có xe (bỏ bớt)'}
    loc = [(names[k], v) for k, v in r['loc'].items() if k in names]
    loc.sort(key=lambda t: t[1])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={'width_ratios': [1.4, 1]})
    ax = axes[0]
    ax.bar(range(len(per)), per, 0.8, color=SERIES[0], edgecolor='white', linewidth=0.5)
    ax.set_title(f'Số ảnh mỗi camera ({len(per)} camera, tổng {sum(per)} ảnh)', fontsize=11, loc='left')
    ax.set_xlabel('camera (sắp xếp giảm dần)')
    ax.set_xticks([])
    style(ax)
    ax = axes[1]
    ax.barh([n for n, _ in loc], [v for _, v in loc], 0.6, color=SERIES[0])
    for i, (_, v) in enumerate(loc):
        ax.text(v + 5, i, str(v), va='center', fontsize=9, color=TEXT)
    ax.set_title('Khung bị loại theo lý do', fontsize=11, loc='left')
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlim(0, max(v for _, v in loc) * 1.2)
    ax.tick_params(axis='y', labelsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_hn_dataset.png', dpi=200)
    plt.close(fig)


def fig_label_sample(data):
    src = Path(data) / 'data_hn_cams/_check/nhan_C062_09_1c86_f00315.jpg'
    im = Image.open(src).convert('RGB')
    im.thumbnail((1400, 1400))
    im.save(OUT / 'fig_hn_label_sample.jpg', quality=85)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='C:/traffic_data')
    a = ap.parse_args()
    fig_hn_vs_mix()
    fig_hn_dataset(a.data)
    fig_label_sample(a.data)
    print('xong')
