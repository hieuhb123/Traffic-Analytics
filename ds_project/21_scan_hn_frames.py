"""Quét video ghi thẳng từ camera Hà Nội (record_direct.py), trích khung ứng viên + chỉ số chất lượng.

Mỗi video: giải mã TUẦN TỰ toàn bộ bằng PyAV để biết khung nào lỗi giải mã (mất gói -> vỡ khối):
khung có lỗi và các khung sau nó tới khung khóa (keyframe) kế tiếp bị đánh dấu 'corrupt'.
Cứ STEP giây lấy 1 khung ứng viên, lưu jpg + chỉ số:
  gray   : tỉ lệ ô 10x10 (ảnh thu 160x90) xám trung tính ~128 và phẳng (màn xám mất dữ liệu)
  green  : tỉ lệ ô phẳng màu xanh lá (G cao, R và B gần 0) (lỗi giải mã HEVC thiếu kênh màu)
  sharp  : phương sai Laplacian trên ảnh 960x540 (độ nét)
  moved  : số điểm ảnh (640x360) đổi > 25 so với khung sau 2 giây; rất nhỏ = đứng hình
           (đồng hồ trên hình nhảy mỗi giây nên khung thật luôn có vài chục điểm đổi)
  bright, sat : độ sáng / độ bão hoà màu trung bình (đánh dấu đêm, hồng ngoại)
Ra: <cands>/<cam>/<cam>_f<idx>.jpg và <cands>/<cam>/metrics.json. Video đã quét thì bỏ qua.
Chạy: python ds_project/21_scan_hn_frames.py --rec <thư mục video> --cands <thư mục ứng viên> [--workers 4]
"""
import argparse, hashlib, json, re, sys
from multiprocessing import Pool
from pathlib import Path
import av, cv2, numpy as np

STEP, LAG = 3.0, 2.0


def block_stats(bgr):
    c = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = c.reshape(9, 10, 16, 10, 3).transpose(0, 2, 1, 3, 4).reshape(9, 16, 100, 3)
    m, s = b.mean(2), b.std(2).max(-1)
    flat = s < 2.5
    # màn xám do giải mã: đúng ~128 và phẳng tuyệt đối (mặt đường đêm cũng xám nhưng vẫn có nhiễu, std > 1)
    gray = ((np.abs(m - 128).max(-1) < 4) & (s < 1.0)).mean()
    green = ((m[..., 1] > 80) & (m[..., 0] < 45) & (m[..., 2] < 45) & flat).mean()
    return float(gray), float(green)


def cam_key(name):
    """Mã cam + 4 ký tự băm tên luồng (cùng mã Cxxx.xx có thể có nhiều luồng: OD, PTZ, CATP_...)."""
    stem = re.sub(r'_\d{4}-\d{2}-\d{2}T[\d-]+$', '', Path(name).stem)
    m = re.search(r'C\d{3}\.\d{2}', stem)
    code = m.group().replace('.', '_') if m else 'X'
    return f"{code}_{hashlib.md5(stem.encode()).hexdigest()[:4]}"


def scan(args):
    video, cands = args
    key = cam_key(video.name)
    out = Path(cands) / key
    if (out / 'metrics.json').exists():
        return key, 'da quet'
    out.mkdir(parents=True, exist_ok=True)
    av.logging.set_level(av.logging.ERROR)
    try:
        cont = av.open(str(video))
    except Exception as e:
        return key, f'loi mo: {e}'
    st = cont.streams.video[0]
    fps = float(st.average_rate or st.guessed_rate or 15)
    step, lag = max(1, round(STEP * fps)), max(1, round(LAG * fps))
    rows, pending, thumbs = [], {}, {}
    dirty, i, n_err = True, -1, 0          # dirty=True tới khung khóa đầu tiên
    for pkt in cont.demux(st):
        with av.logging.Capture() as logs:
            try:
                frames = pkt.decode()
            except av.error.FFmpegError:
                frames = []; logs.append((av.logging.ERROR, 'decode', 'exception'))
        err = any(l[0] <= av.logging.ERROR for l in logs)
        n_err += err
        if err:
            dirty = True
        for fr in frames:
            i += 1
            if fr.key_frame and not err:
                dirty = False
            if i % step == 0 or (i - lag) in pending:
                g = fr.to_ndarray(format='gray')
                th = cv2.resize(g, (640, 360), interpolation=cv2.INTER_AREA)
                if (i - lag) in pending:            # khung +2s của một ứng viên
                    r = pending.pop(i - lag)
                    r['moved'] = int((cv2.absdiff(th, thumbs.pop(i - lag)) > 25).sum())
                if i % step == 0:
                    bgr = fr.to_ndarray(format='bgr24')
                    gray, green = block_stats(bgr)
                    hsv = cv2.cvtColor(cv2.resize(bgr, (320, 180)), cv2.COLOR_BGR2HSV)
                    r = {'idx': i, 't': round(i / fps, 1), 'corrupt': bool(dirty), 'gray': round(gray, 4),
                         'green': round(green, 4),
                         'sharp': round(float(cv2.Laplacian(cv2.resize(g, (960, 540)), cv2.CV_64F).var()), 1),
                         'bright': round(float(g.mean()), 1), 'sat': round(float(hsv[..., 1].mean()), 1),
                         'moved': None, 'w': fr.width, 'h': fr.height}
                    rows.append(r); pending[i] = r; thumbs[i] = th
                    cv2.imwrite(str(out / f'{key}_f{i:05d}.jpg'), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cont.close()
    json.dump({'video': video.name, 'fps': fps, 'frames': i + 1, 'decode_errors': n_err, 'samples': rows},
              open(out / 'metrics.json', 'w', encoding='utf-8'), ensure_ascii=False)
    return key, f'{len(rows)} ung vien, {i + 1} khung, {n_err} goi loi'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rec', required=True)
    ap.add_argument('--cands', required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    vids = sorted(Path(a.rec).glob('*.mp4'))
    print(len(vids), 'video', flush=True)
    with Pool(a.workers) as pool:
        for k, msg in pool.imap_unordered(scan, [(v, a.cands) for v in vids]):
            print(k, msg, flush=True)


if __name__ == '__main__':
    main()
