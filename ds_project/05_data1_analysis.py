"""Phân tích bổ sung với bộ 534 ảnh (data_1, Kaggle "Cars Detection").

Chạy từ thư mục gốc repo, SAU 01 và 02 (cần outputs/images.csv, boxes.csv, eval_results.json):
    python ds_project/05_data1_analysis.py            # ~2 phút trên CPU
    python ds_project/05_data1_analysis.py --no-eval  # chỉ kiểm tra chất lượng + EDA

Hai phần:
    A. Chất lượng + EDA của data_1, đặt cạnh bộ Roboflow (cùng đặc trưng như 01).
    B. Đánh giá chéo: 3 mô hình của 02 chạy trên val/test của data_1, cùng cách tính.
       Kết hợp với eval_results.json ta có ma trận "huấn luyện trên bộ nào -> kiểm tra trên bộ nào".

Đầu ra (ds_project/outputs/):
    data1_boxes.csv, data1_images.csv, data1_quality.json, data1_eda_summary.json
    data1_eval_results.json, cross_dataset.json
    fig_data1_vs_roboflow.png, fig_data1_samples.jpg, fig_cross_dataset.png
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DATA1 = ROOT / "data_1"
OUT = ROOT / "ds_project" / "outputs"

# data_1/data.yaml: 0 car, 1 motorcycle, 2 bus, 3 truck.
# Đổi về thứ tự lớp của bộ Roboflow (0 car, 1 motorcycle, 2 truck, 3 bus) để dùng chung hàm đánh giá.
D1_TO_RF = {0: 0, 1: 1, 2: 3, 3: 2}
NAMES = ["car", "motorcycle", "truck", "bus"]
SPLITS = ["train", "val", "test"]
TINY_PX = 8
# pHash 64 bit. Average-hash 8x8 (dùng ở 01) báo trùng giả trên bộ này: ảnh "trời sáng trên,
# đường tối dưới" cho hash gần nhau dù khác hẳn (đã xem bằng mắt). Cặp gần nhất theo pHash cách 14.
NEAR_DUP_THR = 10
COLORS = {"car": "#2a6fdb", "motorcycle": "#e07b00", "truck": "#2e9e5b", "bus": "#b23a8c"}
DS_COLORS = {"Roboflow": "#2a6fdb", "Bộ 534 ảnh": "#e07b00"}
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})


def load_module(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "ds_project" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_labels(path: Path) -> list[list[str]]:
    return [l.split() for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def letterbox_bounds(im: Image.Image) -> tuple[int, int, int, int]:
    """Vùng ảnh thật bên trong khung 640x480 (bỏ dải viền letterbox một màu)."""
    a = np.asarray(im.convert("L"), dtype=np.int16)
    rows = np.where(a.std(axis=1) > 1)[0]
    cols = np.where(a.std(axis=0) > 1)[0]
    if len(rows) == 0 or len(cols) == 0:
        return 0, 0, im.width, im.height
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


# ---------------------------------------------------------------- A. Chất lượng + EDA
def quality_and_eda() -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    box_rows, img_rows = [], []
    q = defaultdict(list)
    md5_map, hashes = defaultdict(list), {}

    for split in SPLITS:
        img_dir, lbl_dir = DATA1 / "images" / split, DATA1 / "labels" / split
        images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for stem in {p.stem for p in lbl_dir.glob("*.txt")} - {p.stem for p in images}:
            q["orphan_labels"].append(f"{split}/{stem}")
        for img_path in images:
            with Image.open(img_path) as im:
                W, H = im.size
                x0, y0, x1, y1 = letterbox_bounds(im)
                # Hash phần ảnh thật; nếu để cả viền xám, mọi ảnh letterbox đều trông "giống nhau".
                hashes[f"{split}/{img_path.name}"] = imagehash.phash(
                    im.crop((x0, y0, x1, y1)).convert("L"))
            md5_map[hashlib.md5(img_path.read_bytes()).hexdigest()].append(f"{split}/{img_path.name}")
            lbl = lbl_dir / f"{img_path.stem}.txt"
            if not lbl.exists():
                q["missing_label_file"].append(f"{split}/{img_path.name}")
            lines = read_labels(lbl)
            if lbl.exists() and not lines:
                q["empty_label_file"].append(f"{split}/{img_path.name}")

            seen, counts = set(), Counter()
            for parts in lines:
                if tuple(parts) in seen:
                    q["duplicate_box_rows"].append(f"{split}/{img_path.name}")
                    continue
                seen.add(tuple(parts))
                if len(parts) != 5:
                    q["malformed_rows"].append(f"{split}/{img_path.name}")
                    continue
                cls = int(float(parts[0]))
                cx, cy, w, h = map(float, parts[1:])
                if cls not in D1_TO_RF:
                    q["bad_class_id"].append(f"{split}/{img_path.name}")
                    continue
                if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    q["out_of_range_coords"].append(f"{split}/{img_path.name}")
                    continue
                name = NAMES[D1_TO_RF[cls]]
                counts[name] += 1
                wpx, hpx = w * W, h * H
                # Toạ độ so với phần ảnh thật (bỏ viền letterbox) -> so được với bộ Roboflow
                cw, ch = (x1 - x0) / W, (y1 - y0) / H
                box_rows.append({
                    "split": split, "image": img_path.name, "img_w": W, "img_h": H,
                    "class": name, "cx": cx, "cy": cy, "w": w, "h": h,
                    "w_px": wpx, "h_px": hpx,
                    "rel_area": (w * h) / (cw * ch),            # theo diện tích ảnh thật
                    "aspect": wpx / hpx,
                    "short_side_640": min(wpx, hpx) * 640 / max(W, H),
                    "cx_content": (cx - x0 / W) / cw, "cy_content": (cy - y0 / H) / ch,
                })
            img_rows.append({"split": split, "image": img_path.name, "img_w": W, "img_h": H,
                             "content_w": x1 - x0, "content_h": y1 - y0,
                             "n_objects": sum(counts.values()),
                             **{f"n_{c}": counts.get(c, 0) for c in NAMES}})

    boxes, imgs = pd.DataFrame(box_rows), pd.DataFrame(img_rows)

    # Trùng lặp: md5 (y hệt) và average-hash (gần giống, ví dụ cùng ảnh gốc khác augmentation)
    exact_dups = [v for v in md5_map.values() if len(v) > 1]
    keys = list(hashes)
    near_pairs = [(a, b, hashes[a] - hashes[b]) for i, a in enumerate(keys) for b in keys[i + 1:]
                  if hashes[a] - hashes[b] <= NEAR_DUP_THR]
    cross_pairs = [p for p in near_pairs if p[0].split("/")[0] != p[1].split("/")[0]]

    boxes["tiny"] = boxes["short_side_640"] < TINY_PX
    q1, q3 = boxes["aspect"].quantile([0.25, 0.75])
    boxes["aspect_outlier"] = (boxes["aspect"] < q1 - 3 * (q3 - q1)) | (boxes["aspect"] > q3 + 3 * (q3 - q1))

    prep = json.loads((DATA1 / "preparation.json").read_text(encoding="utf-8"))
    imgs["letterboxed"] = (imgs.content_w < imgs.img_w) | (imgs.content_h < imgs.img_h)
    quality = {
        "source": prep["source"]["page_url"],
        "license": prep["source"]["license"],
        "pipeline": {k: prep[k] for k in ("source_images", "rejected_images", "accepted_images_before_deduplication",
                                          "duplicates_removed", "prepared_images", "rejection_reasons")},
        "images_total": int(len(imgs)),
        "images_per_split": imgs["split"].value_counts().reindex(SPLITS).to_dict(),
        "resolutions": {f"{w}x{h}": int(n) for (w, h), n in imgs.groupby(["img_w", "img_h"]).size().items()},
        "images_with_letterbox_padding": int(imgs["letterboxed"].sum()),
        "content_aspect_median": round(float((imgs.content_w / imgs.content_h).median()), 3),
        **{k: len(q[k]) for k in ("missing_label_file", "empty_label_file", "orphan_labels", "malformed_rows",
                                  "bad_class_id", "out_of_range_coords", "duplicate_box_rows")},
        "exact_duplicate_image_groups": len(exact_dups),
        "near_dup_hash": "phash", "near_dup_threshold": NEAR_DUP_THR,
        "near_duplicate_pairs": len(near_pairs),
        "min_phash_distance": int(min(hashes[a] - hashes[b] for i, a in enumerate(keys) for b in keys[i + 1:])),
        "near_duplicate_pairs_across_splits": len(cross_pairs),
        "near_duplicate_examples": [list(p[:2]) + [int(p[2])] for p in near_pairs[:5]],
        "tiny_boxes": int(boxes["tiny"].sum()),
        "aspect_outliers": int(boxes["aspect_outlier"].sum()),
        "aspect_outliers_by_class": boxes[boxes["aspect_outlier"]]["class"].value_counts().to_dict(),
    }

    per_split = boxes.pivot_table(index="class", columns="split", values="image", aggfunc="count",
                                  fill_value=0).reindex(NAMES)[SPLITS]
    summary = {
        "boxes_total": int(len(boxes)),
        "boxes_per_class_per_split": per_split.to_dict(),
        "class_share_all_pct": (per_split.sum(axis=1) / per_split.values.sum() * 100).round(1).to_dict(),
        "objects_per_image": imgs["n_objects"].describe().round(2).to_dict(),
        "images_with_1_object_pct": round(float((imgs.n_objects == 1).mean() * 100), 1),
        "images_with_class_pct": {c: round(float((imgs[f"n_{c}"] > 0).mean() * 100), 1) for c in NAMES},
        "short_side_640_median": boxes.groupby("class")["short_side_640"].median().round(1).reindex(NAMES).to_dict(),
        "rel_area_median_pct": (boxes.groupby("class")["rel_area"].median() * 100).round(2).reindex(NAMES).to_dict(),
        "aspect_median": boxes.groupby("class")["aspect"].median().round(2).reindex(NAMES).to_dict(),
        "corr_cy_vs_rel_area_spearman": round(float(boxes["cy_content"].corr(boxes["rel_area"], method="spearman")), 3),
    }

    boxes.to_csv(OUT / "data1_boxes.csv", index=False)
    imgs.to_csv(OUT / "data1_images.csv", index=False)
    (OUT / "data1_quality.json").write_text(json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "data1_eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return boxes, imgs, quality, summary


def compare_figure(boxes1: pd.DataFrame, imgs1: pd.DataFrame) -> dict:
    """Đặt data_1 cạnh bộ Roboflow trên các đặc trưng chính (dùng outputs của 01)."""
    rf_boxes, rf_imgs = pd.read_csv(OUT / "boxes.csv"), pd.read_csv(OUT / "images.csv")
    ds = {"Roboflow": (rf_boxes, rf_imgs), "Bộ 534 ảnh": (boxes1, imgs1)}

    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    x = np.arange(len(NAMES)); w = 0.38
    for k, (name, (b, _)) in enumerate(ds.items()):
        share = b["class"].value_counts(normalize=True).reindex(NAMES).fillna(0) * 100
        bars = axes[0].bar(x + (k - .5) * w, share.values, w, label=name, color=DS_COLORS[name])
        axes[0].bar_label(bars, fmt="%.0f", fontsize=6, padding=1)
    axes[0].set_xticks(x, NAMES, rotation=20); axes[0].set_ylabel("% số khung bao")
    axes[0].set_title("Tỉ lệ các lớp"); axes[0].legend(frameon=False, fontsize=7)

    for name, (_, im) in ds.items():
        n = im["n_objects"].clip(upper=30)
        axes[1].hist(n, bins=range(0, 32), density=True, alpha=.6, label=name, color=DS_COLORS[name])
    axes[1].set_xlabel("Số xe trong một ảnh (≥30 gộp lại)"); axes[1].set_ylabel("Tỉ lệ ảnh")
    axes[1].set_title("Mật độ xe")

    for k, (name, (b, _)) in enumerate(ds.items()):
        data = [b.loc[b["class"] == c, "rel_area"] * 100 for c in NAMES]
        p = x + (k - .5) * w
        bp = axes[2].boxplot(data, positions=p, widths=w * .9, showfliers=False, patch_artist=True)
        for patch in bp["boxes"]:
            patch.set_facecolor(DS_COLORS[name]); patch.set_alpha(.6)
    axes[2].set_yscale("log"); axes[2].set_xticks(x, NAMES, rotation=20)
    axes[2].set_ylabel("Diện tích khung (% ảnh, log)"); axes[2].set_title("Kích thước xe")
    fig.tight_layout(); fig.savefig(OUT / "fig_data1_vs_roboflow.png"); plt.close(fig)

    return {name: {"images": int(len(im)), "boxes": int(len(b)),
                   "objects_per_image_median": float(im["n_objects"].median()),
                   "objects_per_image_mean": round(float(im["n_objects"].mean()), 2),
                   "rel_area_median_pct": round(float(b["rel_area"].median() * 100), 3),
                   "motorcycle_share_pct": round(float((b["class"] == "motorcycle").mean() * 100), 1)}
            for name, (b, im) in ds.items()}


def sample_figure(imgs1: pd.DataFrame) -> None:
    pick = imgs1[imgs1.split == "test"].sample(8, random_state=1)
    tiles = []
    for _, r in pick.iterrows():
        im = Image.open(DATA1 / "images" / r.split / r.image).convert("RGB")
        d = ImageDraw.Draw(im)
        for parts in read_labels(DATA1 / "labels" / r.split / f"{Path(r.image).stem}.txt"):
            c = NAMES[D1_TO_RF[int(parts[0])]]
            cx, cy, w, h = (float(v) for v in parts[1:])
            W, H = im.size
            d.rectangle([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H],
                        outline=COLORS[c], width=3)
            d.text(((cx - w / 2) * W + 3, (cy - h / 2) * H + 2), c, fill=COLORS[c])
        tiles.append(im.resize((320, 240)))
    grid = Image.new("RGB", (320 * 4, 240 * 2), "white")
    for i, t in enumerate(tiles):
        grid.paste(t, ((i % 4) * 320, (i // 4) * 240))
    grid.save(OUT / "fig_data1_samples.jpg", quality=88)


# ---------------------------------------------------------------- B. Đánh giá chéo
def cross_eval() -> dict:
    ev = load_module("evaluate02", "02_evaluate.py")

    def load_gt(split):
        gts = {}
        for img in sorted((DATA1 / "images" / split).iterdir()):
            rows = read_labels(DATA1 / "labels" / split / f"{img.stem}.txt")
            arr = np.array([[D1_TO_RF[int(r[0])]] + [float(v) for v in r[1:]] for r in rows]) if rows else np.zeros((0, 5))
            gts[img] = arr
        return gts

    gts = {s: load_gt(s) for s in ("val", "test")}
    results = {}
    for name, (path, cmap) in ev.MODELS.items():
        print("Đánh giá trên data_1:", name)
        results[name] = {}
        all_preds, all_gts = {}, {}
        for s, g in gts.items():
            preds = ev.predict(path, cmap, list(g))
            results[name][s], _ = ev.evaluate(preds, g)
            all_preds.update(preds); all_gts.update(g)
        results[name]["val+test"], _ = ev.evaluate(all_preds, all_gts)
        print(json.dumps({k: {m: v[m] for m in ("mAP50", "mAP50-95")} for k, v in results[name].items()}))
    (OUT / "data1_eval_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


def cross_figure(d1: dict) -> dict:
    rf = json.loads((OUT / "eval_results.json").read_text(encoding="utf-8"))
    models = list(d1)
    matrix = {m: {"Roboflow test": {k: rf[m]["test"][k] for k in ("mAP50", "mAP50-95", "precision", "recall")},
                  "Bộ 534 ảnh test": {k: d1[m]["test"][k] for k in ("mAP50", "mAP50-95", "precision", "recall")}}
              for m in models}
    (OUT / "cross_dataset.json").write_text(json.dumps(matrix, indent=2, ensure_ascii=False), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.4, 3))
    x = np.arange(len(models)); w = 0.38
    for k, (col, label) in enumerate([("Roboflow test", f"Test Roboflow ({rf[models[0]]['test']['images']} ảnh)"),
                                      ("Bộ 534 ảnh test", f"Test bộ 534 ảnh ({d1[models[0]]['test']['images']} ảnh)")]):
        vals = [matrix[m][col]["mAP50"] for m in models]
        bars = ax.bar(x + (k - .5) * w, vals, w, label=label, color=list(DS_COLORS.values())[k])
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=1)
    ax.set_xticks(x, models); ax.set_ylim(0, 1.08); ax.set_ylabel("mAP@50")
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=7)
    ax.set_title("Đánh giá chéo: mỗi mô hình trên test của hai bộ dữ liệu")
    fig.tight_layout(); fig.savefig(OUT / "fig_cross_dataset.png"); plt.close(fig)
    return matrix


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-eval", action="store_true", help="bỏ qua phần B (không cần ultralytics/trọng số)")
    args = ap.parse_args()

    boxes1, imgs1, quality, summary = quality_and_eda()
    comp = compare_figure(boxes1, imgs1)
    sample_figure(imgs1)
    print(json.dumps(quality, indent=2, ensure_ascii=False))
    print(json.dumps({**{k: summary[k] for k in ("boxes_total", "class_share_all_pct", "objects_per_image",
                                                 "short_side_640_median", "rel_area_median_pct")},
                      "compare": comp}, indent=2, ensure_ascii=False))
    if not args.no_eval:
        print(json.dumps(cross_figure(cross_eval()), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
