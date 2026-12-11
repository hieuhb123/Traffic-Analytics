"""Convert Ultralytics KITTI (kitti.zip, 8 classes) to the project's 4 classes
(same id order as data/data_train.yaml): 0 car, 1 motorcycle, 2 truck, 3 bus.
    car, van -> car ; truck -> truck ; pedestrian, person_sitting, cyclist, tram, misc -> dropped
KITTI has no motorcycle / bus class, so those stay empty.
Images are hard-linked (same drive) instead of copied.

Usage:
    python ds_project/07_kitti_convert.py <kitti root with images/ labels/> <dst dir>
"""
import os
import sys
from collections import Counter

ID_MAP = {0: 0, 1: 0, 2: 2}
DST_NAMES = ['car', 'motorcycle', 'truck', 'bus']


def main(src, dst):
    for split in ('train', 'val'):
        os.makedirs(f'{dst}/{split}/images', exist_ok=True)
        os.makedirs(f'{dst}/{split}/labels', exist_ok=True)
        c, dropped, empty = Counter(), 0, 0
        for fn in sorted(os.listdir(f'{src}/images/{split}')):
            out_img = f'{dst}/{split}/images/{fn}'
            if not os.path.exists(out_img):
                os.link(f'{src}/images/{split}/{fn}', out_img)
            stem = os.path.splitext(fn)[0]
            lp = f'{src}/labels/{split}/{stem}.txt'
            out = []
            for line in (open(lp) if os.path.exists(lp) else []):
                p = line.split()
                if len(p) != 5:
                    continue
                k = int(p[0])
                if k not in ID_MAP:
                    dropped += 1
                    continue
                out.append(' '.join([str(ID_MAP[k])] + p[1:]))
                c[DST_NAMES[ID_MAP[k]]] += 1
            empty += not out
            with open(f'{dst}/{split}/labels/{stem}.txt', 'w') as f:
                f.write('\n'.join(out) + ('\n' if out else ''))
        print(f'{split}: {dict(c)} dropped={dropped} empty_images={empty}')
    with open(f'{dst}/data.yaml', 'w') as f:
        f.write(f"path: {os.path.abspath(dst)}\ntrain: train/images\nval: val/images\n"
                f"nc: {len(DST_NAMES)}\nnames:\n" + ''.join(f'- {n}\n' for n in DST_NAMES))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
