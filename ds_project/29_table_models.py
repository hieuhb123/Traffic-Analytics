"""Sinh bảng LaTeX so sánh mô hình cho báo cáo: các mô hình đã fine-tune + đúng một mốc không fine-tune (YOLO26s COCO).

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


def ms(d, cls='all'):
    x = d[cls]
    return f"{x['bo_sot_%']:.1f} / {x['bao_sai_%']:.1f}"


def get(d, sz):
    return d.get(str(sz), d.get(sz))


def speed_params(name, src):
    if src == 'ult':
        c = A[f'coco|{name}']
        return c['params_M'], get(c['imgsz'], 640)['toc_do']['fps'], get(c['imgsz'], 1280)['toc_do']['fps']
    c = O['Faster R-CNN MobileNetV3-FPN']
    return c['params_M'], c['imgsz']['640']['fps'], c['imgsz']['1280']['fps']


def accuracy(name, src):
    """(tất cả @640, tất cả @1280, xe máy @1280, mAP VN) hoặc None nếu chưa có."""
    if src == 'ult':
        f = A.get(f'ft|{name}')
        if not f:
            return None
        f6, f12 = get(f['imgsz'], 640)['tat_ca'], get(f['imgsz'], 1280)['tat_ca']
        return ms(f6), ms(f12), ms(f12, 'motorcycle'), f"{f['vn_test']['map50_95']:.3f}"
    f = O.get('Faster R-CNN MobileNetV3-FPN (fine-tune)')
    if not f:
        return None
    f6, f12 = f['imgsz']['640']['nguong']['0.35'], f['imgsz']['1280']['nguong']['0.35']
    vn = json.load(open(ROOT / 'runs/arch_frcnn_mbv3/vn_test.json', encoding='utf-8'))['map50_95']
    return ms(f6), ms(f12), ms(f12, 'motorcycle'), f'{vn:.3f}'


def line(label, fam, params, fps6, fps12, acc, bold=False):
    cells = [fam, f'{params:.1f}\\,M', f'{fps6:.0f}', f'{fps12:.0f}']
    cells += list(acc) if acc else [r'\multicolumn{4}{c}{\emph{đang huấn luyện}}']
    if bold:
        label = rf'\textbf{{{label}}}'
        cells = [rf'\textbf{{{c}}}' for c in cells]
    return f'{label} & ' + ' & '.join(cells) + r' \\'


def main():
    L = [r'\begin{table}[H]', r'\centering',
         r'\caption{So sánh các mô hình đã fine-tune trên cùng dữ liệu (bộ trộn + HN, ảnh 640), chấm trên tập đánh giá 2 '
         r'(215 khung, 23 camera chưa thấy khi huấn luyện), ngưỡng 0.35. Ô: bỏ sót / báo sai (\%); ``Tất cả'' là gộp '
         r'4 lớp. FPS đo trên RTX 3050 Laptop, batch 1, FP32. Dòng đầu là mốc duy nhất không fine-tune. '
         r'In đậm: mô hình được chọn.}',
         r'\label{tab:models}', r'\footnotesize\setlength{\tabcolsep}{3.5pt}',
         r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{@{}llrrrcccc@{}}', r'\toprule',
         r' & & & \multicolumn{2}{c}{\textbf{FPS}} & & & & \\', r'\cmidrule(lr){4-5}',
         r'\textbf{Mô hình} & \textbf{Họ} & \textbf{Tham số} & \textbf{640} & \textbf{1280} & \textbf{Tất cả @640} & '
         r'\textbf{Tất cả @1280} & \textbf{Xe máy @1280} & \textbf{mAP@50--95 VN} \\', r'\midrule']
    c = A['coco|YOLO26s']
    c6, c12 = get(c['imgsz'], 640), get(c['imgsz'], 1280)
    L.append(line(r'YOLO26s \emph{(COCO, không fine-tune)}', 'YOLO', c['params_M'], c6['toc_do']['fps'],
                  c12['toc_do']['fps'], (ms(c6['tat_ca']), ms(c12['tat_ca']), ms(c12['tat_ca'], 'motorcycle'), DASH)))
    L.append(r'\midrule')
    for name, fam, src in ROWS:
        p, f6, f12 = speed_params(name, src)
        L.append(line(name, fam, p, f6, f12, accuracy(name, src), bold=name == SEL))
    L += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    (ROOT / 'ds_project/report/tab_models.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('ghi tab_models.tex')


if __name__ == '__main__':
    main()
