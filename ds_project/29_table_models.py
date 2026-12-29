"""Sinh bảng LaTeX so sánh mô hình cho báo cáo: các mô hình đã fine-tune.

tab_models.tex: ảnh 1280 px (cấu hình chính), kết quả theo lớp. tab_res.tex: kết quả gộp ở ảnh 640 và 1280.

Nguồn: ds_project/outputs/arch_compare.json (YOLO, RT-DETR), other_archs.json (Faster R-CNN),
runs/arch_frcnn_mbv3/vn_test.json. Mô hình chưa train xong hiện "đang huấn luyện"; chạy lại script khi xong.
Tốc độ: đồng hồ thật trên chính mô hình fine-tune (other_archs.json), cùng cách đo cho cả 6 mô hình.
Ra: ds_project/report/tab_models.tex, tab_res.tex (bao_cao.tex \\input hai file này).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ds_project/outputs'
A = json.load(open(OUT / 'arch_compare.json', encoding='utf-8'))['ket_qua']
O = json.load(open(OUT / 'other_archs.json', encoding='utf-8'))
DASH = '--'
SEL = 'YOLO26s'

# tên hiển thị, họ, nguồn
ROWS = [('YOLO26n', 'YOLO', 'ult'), ('YOLOv8s', 'YOLO', 'ult'), ('YOLO11s', 'YOLO', 'ult'), ('YOLO26s', 'YOLO', 'ult'),
        ('Faster R-CNN MobileNetV3', 'Hai bước', 'frcnn'), ('RT-DETR-l', 'Transformer', 'ult')]


def bnb(d, cls):
    x = d[cls]
    return f"{x['bo_sot_%']:.1f} / {x['nham_lop_%']:.1f} / {x['bao_sai_%']:.1f}"


def get(d, sz):
    return d.get(str(sz), d.get(sz))


def fps(name, src, sz):
    key = name if src == 'ult' else 'Faster R-CNN MobileNetV3-FPN'
    return O[f'{key} (fine-tune)']['imgsz'][str(sz)]['fps']


def result(name, src, sz):
    """Kết quả theo lớp ở ảnh sz, ngưỡng 0.35."""
    if src == 'ult':
        return get(A[f'ft|{name}']['imgsz'], sz)['tat_ca']
    return O['Faster R-CNN MobileNetV3-FPN (fine-tune)']['imgsz'][str(sz)]['nguong']['0.35']


def map_vn(name, src):
    """mAP@50--95 trên tập test Roboflow Việt Nam."""
    if src == 'ult':
        return A[f'ft|{name}']['vn_test']['map50_95']
    return json.load(open(ROOT / 'runs/arch_frcnn_mbv3/vn_test.json', encoding='utf-8'))['map50_95']


SHORT = {'Faster R-CNN MobileNetV3': 'Faster R-CNN MBv3'}
CLS = ['car', 'motorcycle', 'truck', 'bus', 'all']


def main():
    gt = result('YOLO26s', 'ult', 1280)
    L = [r'\begin{table}[H]', r'\centering',
         r'\caption{So sánh các mô hình đã fine-tune trên cùng dữ liệu, chạy ở ảnh 1280 px, ngưỡng 0.35, trên tập đánh '
         r'giá (215 khung, 23 camera chưa thấy khi huấn luyện). Ô: bỏ sót / nhầm lớp / báo sai (\%). FPS đo với '
         r'batch 1, FP32, trên GPU RTX 3050 Laptop. mAP VN: mAP@50--95 trên tập test Roboflow Việt Nam. In đậm: mô hình được chọn.}',
         r'\label{tab:models}', r'\footnotesize\setlength{\tabcolsep}{3.5pt}',
         # bảng rộng hơn lề chữ một chút (lấn sang lề mỗi bên 1.2 cm)
         r'\makebox[\textwidth][c]{\resizebox{\dimexpr\textwidth+2.4cm\relax}{!}{%',
         r'\begin{tabular}{@{}lrcccccc@{}}', r'\toprule',
         r'\textbf{Mô hình} & \textbf{FPS} & \textbf{mAP VN} & '
         + ' & '.join(rf'\textbf{{{n}}} ({gt[c]["gt"]})' for n, c in
                      zip(['ô tô', 'xe máy', 'xe tải', 'xe buýt', 'Tất cả'], CLS)) + r' \\', r'\midrule']
    for name, fam, src in ROWS:
        r = result(name, src, 1280)
        cells = [SHORT.get(name, name), f'{fps(name, src, 1280):.1f}', f'{map_vn(name, src):.3f}'] + [bnb(r, c) for c in CLS]
        if name == SEL:
            cells = [rf'\textbf{{{c}}}' for c in cells]
        L.append(' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}}}', r'\end{table}']
    (ROOT / 'ds_project/report/tab_models.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')

    # kết quả gộp ở hai kích thước ảnh
    L = [r'\begin{table}[H]', r'\centering',
         r'\caption{Ảnh hưởng của kích thước ảnh lúc chạy (gộp 4 lớp, ngưỡng 0.35). Mọi mô hình đều được huấn luyện ở '
         r'ảnh 640 px. Kích thước ảnh là độ dài cạnh dài, tính bằng pixel (px).}',
         r'\label{tab:res}', r'\footnotesize', r'\begin{tabular}{@{}lrrrrrr@{}}', r'\toprule',
         r' & \multicolumn{3}{c}{\textbf{Ảnh 640 px}} & \multicolumn{3}{c}{\textbf{Ảnh 1280 px}} \\',
         r'\cmidrule(lr){2-4}\cmidrule(l){5-7}',
         r'\textbf{Mô hình} & Bỏ sót (\%) & Báo sai (\%) & FPS & Bỏ sót (\%) & Báo sai (\%) & FPS \\', r'\midrule']
    for name, fam, src in ROWS:
        cells = [name]
        for sz in (640, 1280):
            r = result(name, src, sz)['all']
            cells += [f"{r['bo_sot_%']:.1f}", f"{r['bao_sai_%']:.1f}", f'{fps(name, src, sz):.1f}']
        if name == SEL:
            cells = [rf'\textbf{{{c}}}' for c in cells]
        L.append(' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (ROOT / 'ds_project/report/tab_res.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('ghi tab_models.tex, tab_res.tex')


if __name__ == '__main__':
    main()
