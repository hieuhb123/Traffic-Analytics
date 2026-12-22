"""Bỏ sót theo kích thước xe: 6 mô hình đã fine-tune, ảnh 1280, ngưỡng 0.35, tập đánh giá 215 khung.

Ghép đúng như 11_video_frame_eval.evaluate_frame (cùng lớp trước, rồi khác lớp = nhầm lớp), nhưng ghi lại
từng xe thật bị bỏ sót để chia theo chiều cao khung (px trên khung gốc 1280x720).
Ra: ds_project/outputs/preds_1280.json  (dự đoán thô, dùng lại khỏi phải chạy mô hình)
    ds_project/outputs/size_miss.json   {model: {nhóm: {gt, bo_sot, nham_lop}}}
    ds_project/outputs/fig_size_miss.png
"""
import importlib.util, json
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ds_project/outputs'
SZ, CONF = 1280, 0.35
BINS = [(12, 24), (24, 48), (48, 96), (96, 10_000)]
BIN_LBL = ['12–24 px', '24–48 px', '48–96 px', '≥ 96 px']


def load_mod(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'ds_project' / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


ev = load_mod('ev', '11_video_frame_eval.py')


def bin_of(h):
    return next(i for i, (a, b) in enumerate(BINS) if a <= h < b)


def score(gt_rows, preds, acc):
    """Như ev.evaluate_frame (không gian 4 lớp), cộng gt/bo_sot/nham_lop theo nhóm chiều cao."""
    gts, ign, thr = [], [], []
    for c, *b in gt_rows:
        t = ev.IOU_MOTO if ev.GT_NAMES[c] == 'motorcycle' else ev.IOU
        if (b[3] - b[1]) < ev.MIN_H:
            ign.append((t, *b))
        else:
            gts.append((c, *b)); thr.append(t)
    preds = [p for p in preds if not any(ev.iou(p[1:], g[1:]) >= g[0] for g in ign)]
    pairs = ev.greedy(gts, preds, same_class=True, thr=thr)
    mg = {g for g, _ in pairs}; mp = {p for _, p in pairs}
    rg = [i for i in range(len(gts)) if i not in mg]
    rp = [i for i in range(len(preds)) if i not in mp]
    cp = ev.greedy([gts[i] for i in rg], [preds[i] for i in rp], same_class=False, thr=[thr[i] for i in rg])
    cg = {rg[g] for g, _ in cp}
    for i, g in enumerate(gts):
        k = bin_of(g[4] - g[2])
        acc[k]['gt'] += 1
        if i in cg:
            acc[k]['nham_lop'] += 1
        elif i in rg:
            acc[k]['bo_sot'] += 1


def predict_all(imgs):
    rp = load_mod('pc', '31_per_camera.py')
    import torch
    arrs = {p: cv2.imread(str(p)) for p in imgs}
    out = {}
    for name, make in rp.models():
        m = make(); m.set_size(SZ)
        out[name] = {p.stem: [[int(x[0])] + [float(v) for v in x[1:5]] + [float(x[5])] for x in m(arrs[p]) if x[5] >= CONF]
                     for p in imgs}
        print('xong', name, flush=True)
        del m; torch.cuda.empty_cache()
    return out


def main():
    W = ROOT / 'data_video_eval2'
    imgs = sorted(p for p in (W / 'images').glob('*.jpg') if (W / 'labels_gt' / f'{p.stem}.txt').exists())
    gt = {p.stem: ev.read_yolo(W / 'labels_gt' / f'{p.stem}.txt', 1280, 720) for p in imgs}
    pf = OUT / 'preds_1280.json'
    if pf.exists():
        preds = json.load(open(pf, encoding='utf-8'))
    else:
        preds = predict_all(imgs)
        json.dump(preds, open(pf, 'w', encoding='utf-8'))
    res = {}
    for name, pp in preds.items():
        acc = [{'gt': 0, 'bo_sot': 0, 'nham_lop': 0} for _ in BINS]
        for s in gt:
            pr = [tuple(x[:5]) for x in pp[s]]
            score(gt[s], pr, acc)
        res[name] = {'all': dict(zip(BIN_LBL, acc))}
        tot = sum(a['bo_sot'] for a in acc) / sum(a['gt'] for a in acc)
        print(f'{name}: tổng bỏ sót {100 * tot:.1f}% |',
              ' '.join(f"{l}: {100 * a['bo_sot'] / a['gt']:.1f}% (n={a['gt']})" for l, a in zip(BIN_LBL, acc)))
    json.dump(res, open(OUT / 'size_miss.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    fig(res)


def fig(res):
    """Cùng kiểu với fig_perclass_miss: mỗi ô một nhóm kích thước, mỗi thanh một mô hình."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rf = load_mod('rf', '32_report_figs2.py')
    keys = list(rf.MODELS)[::-1]; names = [rf.MODELS[k] for k in keys]
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.2), sharey=True)
    for ax, l in zip(axes, BIN_LBL):
        vals = [100 * res[k]['all'][l]['bo_sot'] / res[k]['all'][l]['gt'] for k in keys]
        ax.barh(range(len(vals)), vals, color=[rf.color(n) for n in names], height=0.62)
        for i, v in enumerate(vals):
            sel = names[i] == rf.SEL
            ax.text(v + 1, i, f'{v:.1f}', va='center', fontsize=7.5, color=rf.TEXT if sel else rf.TEXT2,
                    fontweight='bold' if sel else 'normal')
        n = res[keys[0]]['all'][l]['gt']
        ax.set_title(f'{l}  ({n} xe)', loc='left', color=rf.TEXT, fontsize=10)
        ax.set_xlim(0, 65); rf.style(ax, 'x'); ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(names)
    for t, n in zip(axes[0].get_yticklabels(), names):
        if n == rf.SEL:
            t.set_fontweight('bold'); t.set_color(rf.TEXT)
    fig.supxlabel('Bỏ sót (%) theo chiều cao khung xe thật trên khung hình 1280×720, ngưỡng 0.35',
                  fontsize=9, color=rf.TEXT2)
    fig.tight_layout(); fig.savefig(OUT / 'fig_size_miss.png', dpi=200); plt.close(fig)
    print('đã lưu fig_size_miss.png')


if __name__ == '__main__':
    main()
