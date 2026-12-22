"""Hình ví dụ input -> nhãn -> output cho mục 4.2 của báo cáo (khung Cam 4 = C095_12_f01395).

Ra: ds_project/outputs/fig_io_example.jpg
  (a) input: khung hình gốc 1280x720
  (b) nhãn: khung bao nhãn tay, màu theo lớp, đánh số 4 xe ví dụ
  (c) output: khung YOLO26s (ngưỡng 0.35), cùng 4 xe ví dụ
  (d) phóng to 4 xe ví dụ: nhãn và output chồng lên nhau
"""
import importlib.util, json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ds_project/outputs'
spec = importlib.util.spec_from_file_location('rf', ROOT / 'ds_project/32_report_figs2.py')
rf = importlib.util.module_from_spec(spec); spec.loader.exec_module(rf)
ev = rf.ev
FRAME = 'C095_12_f01395'
# 4 xe ví dụ (toạ độ output YOLO26s), cùng thứ tự với bảng trong báo cáo
EX = [[707.1, 228.7, 771.0, 290.2], [1014.0, 244.7, 1104.5, 309.3],
      [689.0, 292.1, 801.8, 429.0], [159.3, 350.2, 229.2, 466.5]]


def panel(ax, img, boxes, title, ex_boxes):
    ax.imshow(img[:, :, ::-1]); ax.set_axis_off()
    ax.set_title(title, loc='left', fontsize=9, color=rf.TEXT)
    for c, x1, y1, x2, y2 in boxes:
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=0.9,
                               edgecolor=rf.CLS_COLOR[ev.GT_NAMES[c]]))
    for k, (x1, y1, x2, y2) in enumerate(ex_boxes, 1):
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=2.2, edgecolor='white'))
        ax.text(x1, y1 - 6, str(k), color='white', fontsize=8, fontweight='bold', va='bottom',
                bbox=dict(boxstyle='round,pad=0.15', fc='#191919', ec='none'))


def main():
    W = ROOT / 'data_video_eval2'
    img = cv2.imread(str(W / 'images' / f'{FRAME}.jpg'))
    gt = ev.read_yolo(W / 'labels_gt' / f'{FRAME}.txt', img.shape[1], img.shape[0])
    pr = json.load(open(OUT / 'qual_preds.json', encoding='utf-8'))[FRAME]['YOLO26s (fine-tune)']
    gt_ex = [max(gt, key=lambda g: ev.iou(p, g[1:]))[1:] for p in EX]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.2))
    axes = axs.ravel()
    axes[0].imshow(img[:, :, ::-1]); axes[0].set_axis_off()
    axes[0].set_title('(a) Input: khung hình 1280×720×3', loc='left', fontsize=10, color=rf.TEXT)
    panel(axes[1], img, gt, f'(b) Nhãn: {len(gt)} khung, người gán', gt_ex)
    panel(axes[2], img, [(p[0], *p[1:5]) for p in pr], f'(c) Output YOLO26s: {len(pr)} khung, độ tin cậy ≥ 0.35', EX)
    # (d) phóng to 4 xe ví dụ: nhãn (nét liền) và output (nét đứt)
    x0, x1, y0, y1 = 120, 1140, 200, 490
    ax = axes[3]
    ax.imshow(img[y0:y1, x0:x1, ::-1], extent=(x0, x1, y1, y0)); ax.set_axis_off()
    ax.set_title('(d) Phóng to 4 xe: nhãn (nét liền), output (nét đứt)', loc='left', fontsize=10, color=rf.TEXT)
    for k, (g, p) in enumerate(zip(gt_ex, EX), 1):
        c = rf.CLS_COLOR['motorcycle' if k == 4 else 'car']
        ax.add_patch(Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1], fill=False, lw=2.2, edgecolor=c))
        ax.add_patch(Rectangle((p[0], p[1]), p[2] - p[0], p[3] - p[1], fill=False, lw=1.6, edgecolor='white', ls='--'))
        ax.text(p[0], p[1] - 5, str(k), color='white', fontsize=9, fontweight='bold', va='bottom',
                bbox=dict(boxstyle='round,pad=0.15', fc='#191919', ec='none'))
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    for cls in ['car', 'motorcycle', 'truck', 'bus']:
        axes[1].plot([], [], color=rf.CLS_COLOR[cls], lw=2, label=f'{ev.GT_NAMES.index(cls)} = {cls}')
    fig.legend(loc='lower center', ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.06, wspace=0.03, hspace=0.12)
    fig.savefig(OUT / 'fig_io_example.jpg', dpi=200); plt.close(fig)
    print('đã lưu fig_io_example.jpg')


if __name__ == '__main__':
    main()
