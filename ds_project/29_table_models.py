"""Sinh bảng LaTeX so sánh mô hình cho báo cáo: các mô hình đã fine-tune, ảnh 1280, kết quả theo lớp.

Nguồn: ds_project/outputs/arch_compare.json (YOLO, RT-DETR), other_archs.json (Faster R-CNN),
runs/arch_frcnn_mbv3/vn_test.json. Mô hình chưa train xong hiện "đang huấn luyện"; chạy lại script khi xong.
Tốc độ lấy từ lần đo trọng số COCO lúc GPU rảnh (cùng kiến trúc nên như nhau sau fine-tune).
Ra: ds_project/report/tab_models.tex (bao_cao.tex \\input file này).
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


def fps1280(name, src):
    if src == 'ult':
        return get(A[f'coco|{name}']['imgsz'], 1280)['toc_do']['fps']
    return O['Faster R-CNN MobileNetV3-FPN']['imgsz']['1280']['fps']


def result1280(name, src):
    """Kết quả theo lớp ở ảnh 1280, ngưỡng 0.35."""
    if src == 'ult':
        return get(A[f'ft|{name}']['imgsz'], 1280)['tat_ca']
    return O['Faster R-CNN MobileNetV3-FPN (fine-tune)']['imgsz']['1280']['nguong']['0.35']


def map_vn(name, src):
    """mAP@50--95 trên tập test Roboflow Việt Nam."""
    if src == 'ult':
        return A[f'ft|{name}']['vn_test']['map50_95']
    return json.load(open(ROOT / 'runs/arch_frcnn_mbv3/vn_test.json', encoding='utf-8'))['map50_95']


SHORT = {'Faster R-CNN MobileNetV3': 'Faster R-CNN MBv3'}
CLS = ['car', 'motorcycle', 'truck', 'bus', 'all']


def main():
    gt = result1280('YOLO26s', 'ult')
    L = [r'\begin{table}[H]', r'\centering',
         r'\caption{So sánh các mô hình đã fine-tune trên cùng dữ liệu, chạy ở ảnh 1280, ngưỡng 0.35, trên tập đánh '
         r'giá (215 khung, 23 camera chưa thấy khi huấn luyện). Ô: bỏ sót / nhầm lớp / báo sai (\%). FPS đo với '
         r'batch 1, FP32. mAP VN: mAP@50--95 trên tập test Roboflow Việt Nam. In đậm: mô hình được chọn.}',
         r'\label{tab:models}', r'\footnotesize\setlength{\tabcolsep}{3.5pt}',
         # bảng rộng hơn lề chữ một chút (lấn sang lề mỗi bên 1.2 cm)
         r'\makebox[\textwidth][c]{\resizebox{\dimexpr\textwidth+2.4cm\relax}{!}{%',
         r'\begin{tabular}{@{}lrcccccc@{}}', r'\toprule',
         r'\textbf{Mô hình} & \textbf{FPS} & \textbf{mAP VN} & '
         + ' & '.join(rf'\textbf{{{n}}} ({gt[c]["gt"]})' for n, c in
                      zip(['ô tô', 'xe máy', 'xe tải', 'xe buýt', 'Tất cả'], CLS)) + r' \\', r'\midrule']
    for name, fam, src in ROWS:
        r = result1280(name, src)
        cells = [SHORT.get(name, name), f'{fps1280(name, src):.0f}', f'{map_vn(name, src):.3f}'] + [bnb(r, c) for c in CLS]
        if name == SEL:
            cells = [rf'\textbf{{{c}}}' for c in cells]
        L.append(' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}}}', r'\end{table}']
    (ROOT / 'ds_project/report/tab_models.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('ghi tab_models.tex')


if __name__ == '__main__':
    main()
