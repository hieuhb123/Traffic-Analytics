"""Sinh bảng LaTeX gộp mọi mô hình (trọng số COCO + fine-tune) cho báo cáo, từ arch_compare.json và other_archs.json.

Ra: ds_project/report/tab_models.tex (bao_cao.tex \\input file này).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ds_project/outputs'
A = json.load(open(OUT / 'arch_compare.json', encoding='utf-8'))['ket_qua']
O = json.load(open(OUT / 'other_archs.json', encoding='utf-8'))
SEL = 'YOLO26s'
FT_VN = {'Faster R-CNN MobileNetV3-FPN': ROOT / 'runs/arch_frcnn_mbv3/vn_test.json'}

GROUPS = [
    ('Họ YOLO, cỡ n', ['YOLOv8n', 'YOLO11n', 'YOLO26n']),
    ('Họ YOLO, cỡ s', ['YOLOv8s', 'YOLO11s', 'YOLO26s']),
    ('Họ YOLO, cỡ m', ['YOLOv8m', 'YOLO11m', 'YOLO26m']),
    ('Transformer', ['RT-DETR-l']),
    ('Hai bước (torchvision)', ['Faster R-CNN R50-FPN v2', 'Faster R-CNN MobileNetV3-FPN']),
    ('Một bước khác YOLO (torchvision)', ['RetinaNet R50-FPN v2', 'FCOS R50-FPN', 'SSD300 VGG16', 'SSDlite320 MobileNetV3']),
    ('Mô hình thầy', ['YOLO26x (thầy)']),
]
DASH = '--'


def ms(d, cls='all'):
    x = d[cls]
    return f"{x['bo_sot_%']:.1f} / {x['bao_sai_%']:.1f}"


def get(d, sz):
    return d.get(str(sz), d.get(sz))


def row_yolo(name):
    c = A[f'coco|{name}']
    f = A.get(f'ft|{name}')
    c6, c12 = get(c['imgsz'], 640), get(c['imgsz'], 1280)
    cells = [f"{c['params_M']:.1f}\\,M", f"{c6['toc_do']['fps']:.0f}", f"{c12['toc_do']['fps']:.0f}",
             ms(c6['tat_ca']), ms(c12['tat_ca']), ms(c12['tat_ca'], 'motorcycle')]
    if f:
        f6, f12 = get(f['imgsz'], 640), get(f['imgsz'], 1280)
        cells += [ms(f6['tat_ca']), ms(f12['tat_ca']), ms(f12['tat_ca'], 'motorcycle'), f"{f['vn_test']['map50_95']:.3f}"]
    else:
        cells += [DASH] * 4
    return cells


def row_tv(name):
    r = O[name]
    sizes = list(r['imgsz'])
    if len(sizes) == 1:  # SSD: kích thước cố định -> đặt vào cột 640, đánh dấu *
        d = r['imgsz'][sizes[0]]
        return [f"{r['params_M']:.1f}\\,M", f"{d['fps']:.0f}\\textsuperscript{{*}}", DASH,
                ms(d['nguong']['0.35']) + '\\textsuperscript{*}', DASH, DASH] + [DASH] * 4
    d6, d12 = r['imgsz']['640'], r['imgsz']['1280']
    cells = [f"{r['params_M']:.1f}\\,M", f"{d6['fps']:.0f}", f"{d12['fps']:.0f}",
             ms(d6['nguong']['0.35']), ms(d12['nguong']['0.35']), ms(d12['nguong']['0.35'], 'motorcycle')]
    ft = O.get(f'{name} (fine-tune)')
    if ft:  # tốc độ lấy theo bản COCO (cùng kiến trúc); † = công thức huấn luyện riêng của torchvision
        f6, f12 = ft['imgsz']['640']['nguong']['0.35'], ft['imgsz']['1280']['nguong']['0.35']
        vn = json.load(open(FT_VN[name], encoding='utf-8'))['map50_95']
        return cells + [ms(f6) + r'\textsuperscript{\dag}', ms(f12), ms(f12, 'motorcycle'), f'{vn:.3f}']
    return cells + [DASH] * 4


SHORT = {'Faster R-CNN R50-FPN v2': 'Faster R-CNN R50-FPN', 'Faster R-CNN MobileNetV3-FPN': 'Faster R-CNN MobileNetV3',
         'RetinaNet R50-FPN v2': 'RetinaNet R50-FPN', 'SSDlite320 MobileNetV3': 'SSDlite320 MobileNetV3'}


def main():
    L = [r'\begin{landscape}',
         r'\begin{table}[p]',
         r'\centering',
         r'\caption{So sánh 17 mô hình trên tập đánh giá 2 (215 khung, 23 camera chưa thấy khi huấn luyện), ngưỡng 0.35. '
         r'Ô: bỏ sót / báo sai (\%); ``Tất cả'' là gộp 4 lớp. FPS đo trên RTX 3050 Laptop, batch 1, FP32. '
         r'Phần \emph{Fine-tune}: khởi tạo COCO, huấn luyện cùng công thức trên bộ trộn + HN (mục~\ref{sec:arch}); '
         r'``--'' là mô hình không fine-tune. In đậm: mô hình được chọn.}',
         r'\label{tab:models}',
         r'\footnotesize\setlength{\tabcolsep}{4pt}',
         r'\begin{tabular}{@{}lrrrcccccccc@{}}',
         r'\toprule',
         r' & & \multicolumn{2}{c}{\textbf{FPS}} & \multicolumn{3}{c}{\textbf{Trọng số COCO}} & '
         r'\multicolumn{4}{c}{\textbf{Fine-tune}} \\',
         r'\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-11}',
         r'\textbf{Mô hình} & \textbf{Tham số} & \textbf{640} & \textbf{1280} & \textbf{Tất cả @640} & '
         r'\textbf{Tất cả @1280} & \textbf{Xe máy @1280} & \textbf{Tất cả @640} & \textbf{Tất cả @1280} & '
         r'\textbf{Xe máy @1280} & \textbf{mAP@50--95 VN} \\',
         r'\midrule']
    L[6] = r'\resizebox{\linewidth}{!}{%' + '\n' + r'\begin{tabular}{@{}lrrrccccccc@{}}'
    for gi, (title, names) in enumerate(GROUPS):
        if gi:
            L.append(r'\midrule')
        L.append(rf'\multicolumn{{11}}{{@{{}}l}}{{\emph{{{title}}}}} \\')
        for n in names:
            cells = row_yolo(n) if f'coco|{n}' in A else row_tv(n)
            label = SHORT.get(n, n)
            if n == SEL:
                label = rf'\textbf{{{label}}}'
                cells = [rf'\textbf{{{c}}}' if c != DASH else c for c in cells]
            L.append(rf'\quad {label} & ' + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}}', r'\\[3pt]',
          r'{\footnotesize\textsuperscript{*} SSD300 và SSDlite dùng ảnh cố định 300 và 320 px. '
          r'FPS của các mô hình torchvision đo bằng đồng hồ thật từ ảnh gốc đến khung cuối; YOLO26s đo theo cách '
          r'này được 115 và 43 khung/giây, khớp với cách đo của Ultralytics dùng cho các dòng YOLO. '
          r'\textsuperscript{\dag} Faster R-CNN fine-tune bằng script riêng (\texttt{30\_train\_frcnn.py}): '
          r'cùng dữ liệu, cùng ảnh 640 và cùng cách chọn checkpoint theo mAP val, nhưng 12 epoch, SGD và chỉ tăng cường '
          r'bằng lật ngang (không có mosaic như Ultralytics).}',
          r'\end{table}', r'\end{landscape}']
    (ROOT / 'ds_project/report/tab_models.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
