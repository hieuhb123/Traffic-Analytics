"""Chuỗi tự động: quay camera Hà Nội -> lọc khung -> yolo26x gán nhãn -> train lại -> so với model trộn.

Bước (mỗi bước xong ghi dấu vào <DATA>/state.json, chạy lại thì bỏ qua bước đã xong):
  0. Chờ server camera: lấy danh sách cam; lỗi hoặc < MIN_ONLINE cam online thì thử lại sau 30 phút,
     quá DEADLINE (giờ) thì dừng (để video vẫn là ban ngày).
  1. Quay: record_direct.py --all, mỗi cam DUR giây, CONC cam đồng thời -> <DATA>/recordings
  2. Quét khung: 21_scan_hn_frames.py -> <DATA>/hn_cands
  3. Lọc + gán nhãn + chọn ~8000 ảnh: 22_select_hn_train.py -> <DATA>/data_hn_cams
  4. Chia cam của data_hn_cams 90/10 (theo camera) thành train/val; train tiếp từ model trộn trên
     data_mix_4cls + data_hn_cams (cùng imgsz 640 như model trộn để so sánh công bằng).
  5. So sánh: 20_eval_multicam.py (215 khung, 23 cam có nhãn sửa tay, không cam nào dùng để train)
     + mAP trên VN test (kiểm tra không kém đi) -> ds_project/outputs/hn_vs_mix.{md,json}
Log: <DATA>/pipeline.log
Chạy: .venv/Scripts/python.exe ds_project/23_hn_pipeline.py [--data C:/traffic_data]
"""
import argparse, json, random, subprocess, sys, time, traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
REC_SCRIPT = ROOT / 'colectdata/xem_camera/record_direct.py'
MIX_W = ROOT / 'runs/mix_4cls_yolo26s/weights/best.pt'
RUN_NAME = 'hn_mix_yolo26s'
MIN_ONLINE, RETRY_MIN, DEADLINE_H = 30, 30, 16
DUR, CONC = 300, 20
EPOCHS, PATIENCE = 25, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='C:/traffic_data')
    a = ap.parse_args()
    D = Path(a.data); D.mkdir(parents=True, exist_ok=True)
    REC, CANDS, HN = D / 'recordings', D / 'hn_cands', D / 'data_hn_cams'
    state_f = D / 'state.json'
    state = json.load(open(state_f)) if state_f.exists() else {}
    logf = open(D / 'pipeline.log', 'a', encoding='utf-8')

    def log(s):
        line = f'{datetime.now():%Y-%m-%d %H:%M:%S} {s}'
        print(line, flush=True); logf.write(line + '\n'); logf.flush()

    def done(step):
        state[step] = datetime.now().isoformat(timespec='seconds')
        json.dump(state, open(state_f, 'w'), indent=1)
        log(f'== xong buoc {step}')

    def run(cmd, name):
        log(f'>> {name}: {" ".join(map(str, cmd))}')
        with open(D / f'{name}.out.log', 'a', encoding='utf-8') as out:
            r = subprocess.run([str(c) for c in cmd], stdout=out, stderr=subprocess.STDOUT, cwd=str(ROOT),
                               env={**__import__('os').environ, 'PYTHONIOENCODING': 'utf-8'})
        if r.returncode != 0:
            raise RuntimeError(f'{name} loi (ma {r.returncode}), xem {D / (name + ".out.log")}')

    log('=== bat dau chuoi HN ===')
    # 0 + 1. chờ server rồi quay
    if 'record' not in state:
        sys.path.insert(0, str(REC_SCRIPT.parent))
        import record_direct as rd
        while True:
            try:
                cams = rd.get_cameras()
                on = [c for c in cams if c.get('status') == 1 and c.get('isActive', 1) == 1 and rd.wss_of(c)]
                log(f'server cam: {len(cams)} cam, {len(on)} online')
                if len(on) >= MIN_ONLINE:
                    break
            except Exception as e:
                log(f'server cam loi: {type(e).__name__}: {e}')
            if datetime.now().hour >= DEADLINE_H:
                log(f'qua {DEADLINE_H}h van khong vao duoc server -> dung'); return
            log(f'thu lai sau {RETRY_MIN} phut'); time.sleep(RETRY_MIN * 60)
        run([PY, REC_SCRIPT, '--all', '--dur', DUR, '--conc', CONC, '--out', REC], 'record')
        n = len(list(REC.glob('*.mp4')))
        log(f'quay xong {n} video')
        if n < 20:
            raise RuntimeError('qua it video quay duoc')
        done('record')
    if 'scan' not in state:
        run([PY, ROOT / 'ds_project/21_scan_hn_frames.py', '--rec', REC, '--cands', CANDS, '--workers', 4], 'scan')
        done('scan')
    if 'select' not in state:
        run([PY, ROOT / 'ds_project/22_select_hn_train.py', '--cands', CANDS, '--out', HN], 'select')
        log('chon anh: ' + json.dumps({k: v for k, v in json.load(open(HN / 'report.json', encoding='utf-8')).items()
                                       if k in ('loc', 'so_anh', 'so_cam', 'so_nhan', 'tran_moi_cam')}, ensure_ascii=False))
        done('select')
    yaml_p = D / 'data_mix_hn.yaml'
    if 'split' not in state:
        imgs = sorted((HN / 'images').glob('*.jpg'))
        cams = sorted({p.stem.rsplit('_f', 1)[0] for p in imgs})
        rng = random.Random(0); rng.shuffle(cams)
        val_c = set(cams[:max(1, len(cams) // 10)])
        tr = [str(p).replace('\\', '/') for p in imgs if p.stem.rsplit('_f', 1)[0] not in val_c]
        va = [str(p).replace('\\', '/') for p in imgs if p.stem.rsplit('_f', 1)[0] in val_c]
        (HN / 'train.txt').write_text('\n'.join(tr) + '\n'); (HN / 'val.txt').write_text('\n'.join(va) + '\n')
        mix = str(ROOT / 'data_mix_4cls').replace('\\', '/')
        yaml_p.write_text(f'train:\n  - {mix}/train/images\n  - {HN.as_posix()}/train.txt\n'
                          f'val:\n  - {mix}/valid/images\n  - {HN.as_posix()}/val.txt\n'
                          'nc: 4\nnames:\n  - car\n  - motorcycle\n  - truck\n  - bus\n')
        log(f'chia: {len(tr)} anh train, {len(va)} anh val ({len(val_c)} cam)')
        done('split')
    new_w = ROOT / 'runs' / RUN_NAME / 'weights/best.pt'
    if 'train' not in state:
        from ultralytics import YOLO
        last = ROOT / 'runs' / RUN_NAME / 'weights/last.pt'
        if last.exists():
            log('train tiep tu last.pt'); YOLO(str(last)).train(resume=True)
        else:
            log(f'train: tu model tron, {EPOCHS} epoch, imgsz 640')
            YOLO(str(MIX_W)).train(data=str(yaml_p), epochs=EPOCHS, imgsz=640, batch=8, patience=PATIENCE,
                                   workers=4, project=str(ROOT / 'runs'), name=RUN_NAME, exist_ok=True,
                                   close_mosaic=5, plots=False)
        done('train')
    if 'eval' not in state:
        run([PY, ROOT / 'ds_project/20_eval_multicam.py', '--extra', f'model HN={new_w.relative_to(ROOT).as_posix()}',
             '--out', 'hn_vs_mix'], 'eval_multicam')
        from ultralytics import YOLO
        vn = {}
        for nm, w in (('model trộn', MIX_W), ('model HN', new_w)):
            r = YOLO(str(w)).val(data=str(ROOT / 'data_mix_4cls/data.yaml'), split='test', imgsz=640, batch=8,
                                 workers=0, verbose=False, plots=False, project=str(ROOT / 'runs/cross_eval'),
                                 name=f'vn_test_{RUN_NAME}_{len(vn)}', exist_ok=True)
            vn[nm] = {'mAP50': round(float(r.box.map50), 4), 'mAP50-95': round(float(r.box.map), 4)}
        md = ROOT / 'ds_project/outputs/hn_vs_mix.md'
        md.write_text(md.read_text(encoding='utf-8') + '\n## VN test (Roboflow, kiểm tra không kém đi)\n\n'
                      '| Model | mAP50 | mAP50-95 |\n|---|---|---|\n' +
                      ''.join(f"| {k} | {v['mAP50']} | {v['mAP50-95']} |\n" for k, v in vn.items()), encoding='utf-8')
        log('VN test: ' + json.dumps(vn, ensure_ascii=False))
        done('eval')
    log('=== HOAN TAT. Ket qua: ds_project/outputs/hn_vs_mix.md ===')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        d = Path(sys.argv[sys.argv.index('--data') + 1]) if '--data' in sys.argv else Path('C:/traffic_data')
        d.mkdir(parents=True, exist_ok=True)
        with open(d / 'pipeline.log', 'a', encoding='utf-8') as f:
            f.write(f'{datetime.now():%Y-%m-%d %H:%M:%S} LOI:\n{traceback.format_exc()}\n')
        raise
