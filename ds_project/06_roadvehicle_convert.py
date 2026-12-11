"""Convert Kaggle 'Road Vehicle Images Dataset' (ashfakyeafi, 21 Bangladeshi classes)
to the project's 4 classes (same id order as data/data_train.yaml):
    0 car, 1 motorcycle, 2 truck, 3 bus
Dropped classes (rickshaw, CNG, auto rickshaw, human hauler, bicycle, wheelbarrow)
are simply removed from the label files, so those objects become background.
Exact duplicate label lines are removed.

Usage:
    python ds_project/06_roadvehicle_convert.py <src trafic_data dir> <dst dir>
"""
import os
import shutil
import sys
from collections import Counter

SRC_NAMES = ['ambulance', 'army vehicle', 'auto rickshaw', 'bicycle', 'bus', 'car',
             'garbagevan', 'human hauler', 'minibus', 'minivan', 'motorbike', 'pickup',
             'policecar', 'rickshaw', 'scooter', 'suv', 'taxi', 'three wheelers -CNG-',
             'truck', 'van', 'wheelbarrow']
DST_NAMES = ['car', 'motorcycle', 'truck', 'bus']
MAPPING = {
    'car': 'car', 'suv': 'car', 'taxi': 'car', 'policecar': 'car',
    'minivan': 'car', 'van': 'car', 'ambulance': 'car',
    'motorbike': 'motorcycle', 'scooter': 'motorcycle',
    'truck': 'truck', 'pickup': 'truck', 'army vehicle': 'truck', 'garbagevan': 'truck',
    'bus': 'bus', 'minibus': 'bus',
}
ID_MAP = {i: DST_NAMES.index(MAPPING[n]) for i, n in enumerate(SRC_NAMES) if n in MAPPING}


def main(src, dst):
    stats = {}
    for split in ('train', 'valid'):
        img_in, lbl_in = os.path.join(src, split, 'images'), os.path.join(src, split, 'labels')
        img_out, lbl_out = os.path.join(dst, split, 'images'), os.path.join(dst, split, 'labels')
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)
        c, dropped, dups, empty = Counter(), 0, 0, 0
        for fn in sorted(os.listdir(img_in)):
            stem = os.path.splitext(fn)[0]
            shutil.copy2(os.path.join(img_in, fn), os.path.join(img_out, fn))
            lp = os.path.join(lbl_in, stem + '.txt')
            out, seen = [], set()
            if os.path.exists(lp):
                for line in open(lp):
                    p = line.split()
                    if len(p) != 5:
                        continue
                    cls = int(p[0])
                    if cls not in ID_MAP:
                        dropped += 1
                        continue
                    row = ' '.join([str(ID_MAP[cls])] + p[1:])
                    if row in seen:
                        dups += 1
                        continue
                    seen.add(row)
                    out.append(row)
                    c[DST_NAMES[ID_MAP[cls]]] += 1
            empty += not out
            with open(os.path.join(lbl_out, stem + '.txt'), 'w') as f:
                f.write('\n'.join(out) + ('\n' if out else ''))
        stats[split] = dict(c)
        print(f'{split}: {dict(c)} dropped={dropped} duplicates_removed={dups} empty_images={empty}')

    with open(os.path.join(dst, 'data.yaml'), 'w') as f:
        f.write(f"path: {os.path.abspath(dst)}\ntrain: train/images\nval: valid/images\n"
                f"nc: {len(DST_NAMES)}\nnames:\n" + ''.join(f'- {n}\n' for n in DST_NAMES))
    return stats


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
