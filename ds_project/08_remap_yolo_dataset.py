"""Generic YOLO label remapper used for the vehicledataset (Malaysia) / tesi (Montreal)
cross-dataset experiment. Images are hard-linked (same drive), labels are rewritten.

Usage:
    python ds_project/08_remap_yolo_dataset.py <src root> <dst root> <map> <names> [splits]
      map    : comma list src:dst, dst=-1 drops the box   e.g. "0:-1,1:0"
      names  : comma list of destination class names      e.g. "vehicle"
      splits : comma list of split dirs (default train,valid,test; missing ones skipped)

Used here:
    vehicledataset (motorcycle, vehicle)                       -> "0:-1,1:0"         names "vehicle"
    tesi (bus, construction, cyclist, pedestrian, vehicle)     -> "0:0,1:-1,2:-1,3:-1,4:0" names "vehicle"
"""
import os
import sys
from collections import Counter


def main(src, dst, mapping, names, splits=('train', 'valid', 'test')):
    m = {int(a): int(b) for a, b in (kv.split(':') for kv in mapping.split(','))}
    names = names.split(',')
    present = []
    for split in splits:
        if not os.path.isdir(f'{src}/{split}/images'):
            continue
        present.append(split)
        os.makedirs(f'{dst}/{split}/images', exist_ok=True)
        os.makedirs(f'{dst}/{split}/labels', exist_ok=True)
        c, dropped, dups, empty = Counter(), 0, 0, 0
        for fn in sorted(os.listdir(f'{src}/{split}/images')):
            out_img = f'{dst}/{split}/images/{fn}'
            if not os.path.exists(out_img):
                os.link(f'{src}/{split}/images/{fn}', out_img)
            stem = os.path.splitext(fn)[0]
            lp = f'{src}/{split}/labels/{stem}.txt'
            out, seen = [], set()
            for line in (open(lp) if os.path.exists(lp) else []):
                p = line.split()
                if len(p) > 5 and len(p) % 2 == 1:  # polygon -> enclosing bbox
                    xs, ys = list(map(float, p[1::2])), list(map(float, p[2::2]))
                    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                    p = [p[0]] + [f'{v:.6f}' for v in ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)]
                if len(p) != 5:
                    continue
                k = m.get(int(p[0]), -1)
                if k < 0:
                    dropped += 1
                    continue
                row = ' '.join([str(k)] + p[1:])
                if row in seen:
                    dups += 1
                    continue
                seen.add(row)
                out.append(row)
                c[names[k]] += 1
            empty += not out
            with open(f'{dst}/{split}/labels/{stem}.txt', 'w') as f:
                f.write('\n'.join(out) + ('\n' if out else ''))
        print(f'{split}: {dict(c)} dropped={dropped} duplicates_removed={dups} empty_images={empty}')
    val = 'valid' if 'valid' in present else present[-1]
    with open(f'{dst}/data.yaml', 'w') as f:
        f.write(f"path: {os.path.abspath(dst)}\ntrain: train/images\nval: {val}/images\n"
                + (f"test: test/images\n" if 'test' in present else '')
                + f"nc: {len(names)}\nnames:\n" + ''.join(f'- {n}\n' for n in names))


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2], a[3], a[4], tuple(a[5].split(',')) if len(a) > 5 else ('train', 'valid', 'test'))
