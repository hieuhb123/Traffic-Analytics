"""Bước 2-4 của quy trình: thu thập (kiểm kê), tiền xử lý và EDA cho bộ Roboflow.

Chạy từ thư mục gốc repo:
    python ds_project/01_preprocess_eda.py

Đầu ra (ds_project/outputs/):
    boxes.csv          một dòng / một khung bao, kèm các đặc trưng đã tính
    images.csv         một dòng / một ảnh, kèm số xe theo lớp
    quality.json       kết quả kiểm tra chất lượng (thiếu nhãn, trùng, lỗi, outlier)
    eda_summary.json   thống kê mô tả dùng trong báo cáo
    fig_*.png          biểu đồ EDA
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "ds_project" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

# data.yaml gốc chỉ ghi '0'..'3'; tên lớp đã xác định bằng cách cắt ảnh từng khung.
CLASS_NAMES = {0: "car", 1: "motorcycle", 2: "truck", 3: "bus"}
SPLITS = {"train": "train", "val": "valid", "test": "test"}
TINY_PX = 8  # cạnh ngắn < 8 px coi là outlier (gần như không nhìn thấy ở 640 px)
SCENE_THR = 4  # khoảng cách average-hash 8x8 tới ảnh train <= 4 -> cùng cảnh camera

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
COLORS = {"car": "#2a6fdb", "motorcycle": "#e07b00", "truck": "#2e9e5b", "bus": "#b23a8c"}


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> None:
    box_rows, img_rows = [], []
    q = defaultdict(list)
    md5_map, ahash_map = defaultdict(list), defaultdict(list)
    hashes = {}

    # ---------- 1. Kiểm kê + đọc nhãn ----------
    for split, folder in SPLITS.items():
        img_dir, lbl_dir = DATA / folder / "images", DATA / folder / "labels"
        images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        label_stems = {p.stem for p in lbl_dir.glob("*.txt")}
        for stem in label_stems - {p.stem for p in images}:
            q["orphan_labels"].append(f"{split}/{stem}")

        for img_path in images:
            with Image.open(img_path) as im:
                W, H = im.size
                ah = str(imagehash.average_hash(im.convert("L"), hash_size=8))
            md5_map[md5(img_path)].append(f"{split}/{img_path.name}")
            ahash_map[ah].append(f"{split}/{img_path.name}")
            hashes[(split, img_path.name)] = imagehash.hex_to_hash(ah)

            lbl = lbl_dir / f"{img_path.stem}.txt"
            if not lbl.exists():
                q["missing_label_file"].append(f"{split}/{img_path.name}")
                lines = []
            else:
                lines = [l.split() for l in lbl.read_text().splitlines() if l.strip()]
            if lbl.exists() and not lines:
                q["empty_label_file"].append(f"{split}/{img_path.name}")

            seen, counts = set(), Counter()
            for parts in lines:
                key = tuple(parts)
                if key in seen:
                    q["duplicate_box_rows"].append(f"{split}/{img_path.name}")
                    continue
                seen.add(key)
                if len(parts) != 5:
                    q["malformed_rows"].append(f"{split}/{img_path.name}")
                    continue
                cls = int(float(parts[0]))
                cx, cy, w, h = map(float, parts[1:])
                if cls not in CLASS_NAMES:
                    q["bad_class_id"].append(f"{split}/{img_path.name}")
                    continue
                if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    q["out_of_range_coords"].append(f"{split}/{img_path.name}")
                    continue
                name = CLASS_NAMES[cls]
                counts[name] += 1
                wpx, hpx = w * W, h * H
                box_rows.append({
                    "split": split, "image": img_path.name, "img_w": W, "img_h": H,
                    "class": name, "cx": cx, "cy": cy, "w": w, "h": h,
                    # Feature engineering
                    "w_px": wpx, "h_px": hpx,
                    "rel_area": w * h,
                    "aspect": wpx / hpx,
                    "short_side_640": min(wpx, hpx) * 640 / max(W, H),
                })
            img_rows.append({"split": split, "image": img_path.name, "img_w": W, "img_h": H,
                             "n_objects": sum(counts.values()),
                             **{f"n_{c}": counts.get(c, 0) for c in CLASS_NAMES.values()}})

    boxes, imgs = pd.DataFrame(box_rows), pd.DataFrame(img_rows)

    # ---------- 2. Trùng lặp ----------
    exact_dups = [v for v in md5_map.values() if len(v) > 1]
    near_dups = [v for v in ahash_map.values() if len(v) > 1]
    cross_split = [v for v in near_dups if len({x.split("/")[0] for x in v}) > 1]
    # Khoảng cách hash nhỏ nhất tới ảnh train: <= SCENE_THR coi là cùng cảnh camera với train
    # (đã kiểm tra bằng mắt: cùng camera, cách nhau vài giây, chỉ khác vị trí xe).
    train_hashes = [h for (s, _), h in hashes.items() if s == "train"]
    imgs["min_hash_dist_to_train"] = [
        None if s == "train" else min(hashes[(s, n)] - t for t in train_hashes)
        for s, n in zip(imgs["split"], imgs["image"])]
    imgs["seen_scene"] = imgs["min_hash_dist_to_train"].apply(
        lambda d: None if pd.isna(d) else bool(d <= SCENE_THR))
    leakage = {s: {"seen_scene": int((imgs[imgs.split == s]["seen_scene"] == True).sum()),
                   "new_scene": int((imgs[imgs.split == s]["seen_scene"] == False).sum())}
               for s in ["val", "test"]}

    # ---------- 3. Outlier ----------
    boxes["tiny"] = boxes["short_side_640"] < TINY_PX
    q1, q3 = boxes["aspect"].quantile([0.25, 0.75])
    iqr = q3 - q1
    boxes["aspect_outlier"] = (boxes["aspect"] < q1 - 3 * iqr) | (boxes["aspect"] > q3 + 3 * iqr)

    quality = {
        "images_total": int(len(imgs)),
        "images_per_split": imgs["split"].value_counts().to_dict(),
        "resolutions": {f"{w}x{h}": int(n) for (w, h), n in
                        imgs.groupby(["img_w", "img_h"]).size().sort_values(ascending=False).items()},
        "missing_label_file": len(q["missing_label_file"]),
        "empty_label_file": len(q["empty_label_file"]),
        "orphan_labels": len(q["orphan_labels"]),
        "malformed_rows": len(q["malformed_rows"]),
        "bad_class_id": len(q["bad_class_id"]),
        "out_of_range_coords": len(q["out_of_range_coords"]),
        "duplicate_box_rows": len(q["duplicate_box_rows"]),
        "exact_duplicate_image_groups": len(exact_dups),
        "near_duplicate_image_groups": len(near_dups),
        "near_duplicate_groups_across_splits": len(cross_split),
        "scene_threshold_hash_dist": SCENE_THR,
        "val_test_scene_overlap_with_train": leakage,
        "near_duplicate_examples": near_dups[:5],
        "tiny_boxes": int(boxes["tiny"].sum()),
        "tiny_boxes_by_class": boxes[boxes["tiny"]]["class"].value_counts().to_dict(),
        "aspect_outliers": int(boxes["aspect_outlier"].sum()),
        "aspect_outliers_by_class": boxes[boxes["aspect_outlier"]]["class"].value_counts().to_dict(),
        "tiny_threshold_px_at_640": TINY_PX,
    }

    # ---------- 4. Thống kê mô tả ----------
    order = list(CLASS_NAMES.values())
    per_split = boxes.pivot_table(index="class", columns="split", values="image",
                                  aggfunc="count", fill_value=0).reindex(order)[["train", "val", "test"]]
    desc = boxes.groupby("class")[["short_side_640", "rel_area", "aspect"]].describe().reindex(order)
    corr_cols = ["n_car", "n_motorcycle", "n_truck", "n_bus", "n_objects"]
    corr = imgs[corr_cols].corr().round(3)
    box_corr_cols = ["cx", "cy", "rel_area", "aspect"]
    box_corr = boxes[box_corr_cols].corr().round(3)
    # Xu hướng: kích thước theo vị trí dọc (gần camera = dưới ảnh = to hơn?)
    boxes["cy_bin"] = pd.cut(boxes["cy"], bins=[0, .2, .4, .6, .8, 1.0], include_lowest=True)
    size_by_row = boxes.groupby("cy_bin", observed=True)["rel_area"].median()

    summary = {
        "boxes_total": int(len(boxes)),
        "boxes_per_class_per_split": per_split.to_dict(),
        "class_share_train_pct": (per_split["train"] / per_split["train"].sum() * 100).round(1).to_dict(),
        "objects_per_image": imgs["n_objects"].describe().round(2).to_dict(),
        "images_with_class_pct": {c: round(float((imgs[f"n_{c}"] > 0).mean() * 100), 1) for c in order},
        "short_side_640_median": boxes.groupby("class")["short_side_640"].median().round(1).reindex(order).to_dict(),
        "rel_area_median_pct": (boxes.groupby("class")["rel_area"].median() * 100).round(3).reindex(order).to_dict(),
        "aspect_median": boxes.groupby("class")["aspect"].median().round(2).reindex(order).to_dict(),
        "image_level_corr": corr.to_dict(),
        "box_level_corr": box_corr.to_dict(),
        "median_rel_area_pct_by_vertical_band": {str(k): round(float(v) * 100, 3) for k, v in size_by_row.items()},
        "corr_cy_vs_rel_area_spearman": round(float(boxes["cy"].corr(boxes["rel_area"], method="spearman")), 3),
    }

    boxes.drop(columns=["cy_bin"]).to_csv(OUT / "boxes.csv", index=False)
    imgs.to_csv(OUT / "images.csv", index=False)
    desc.round(4).to_csv(OUT / "box_feature_describe.csv")
    (OUT / "quality.json").write_text(json.dumps(quality, indent=2, ensure_ascii=False))
    (OUT / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))

    # ---------- 5. Biểu đồ ----------
    fig, ax = plt.subplots(figsize=(6, 3))
    x = np.arange(len(order)); wbar = 0.27
    for i, (s, lab) in enumerate([("train", "Train"), ("val", "Validation"), ("test", "Test")]):
        bars = ax.bar(x + (i - 1) * wbar, per_split[s].values, wbar, label=lab,
                      color=["#2a6fdb", "#7fa9ec", "#c5d8f6"][i])
        ax.bar_label(bars, fontsize=6, padding=1)
    ax.set_yscale("log"); ax.set_ylim(5, 20000)
    ax.set_xticks(x, order); ax.set_ylabel("Số khung bao (thang log)"); ax.legend(frameon=False, ncol=3)
    ax.set_title("Số khung bao theo lớp và tập dữ liệu")
    fig.tight_layout(); fig.savefig(OUT / "fig_class_distribution.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(imgs["n_objects"], bins=range(0, int(imgs["n_objects"].max()) + 2), color="#2a6fdb")
    ax.set_xlabel("Số xe trong một ảnh"); ax.set_ylabel("Số ảnh")
    ax.set_title("Phân bố số xe trên mỗi ảnh")
    fig.tight_layout(); fig.savefig(OUT / "fig_objects_per_image.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3))
    data = [boxes.loc[boxes["class"] == c, "short_side_640"] for c in order]
    bp = ax.boxplot(data, tick_labels=order, showfliers=False, patch_artist=True)
    for patch, c in zip(bp["boxes"], order):
        patch.set_facecolor(COLORS[c]); patch.set_alpha(.6)
    ax.axhline(TINY_PX, color="red", lw=1, ls="--")
    ax.text(0.55, TINY_PX + 4, f"ngưỡng outlier {TINY_PX} px", color="red", fontsize=7)
    ax.set_ylabel("Cạnh ngắn (px, ảnh 640)"); ax.set_title("Kích thước khung bao theo lớp")
    fig.tight_layout(); fig.savefig(OUT / "fig_box_size_by_class.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    from matplotlib.colors import LogNorm
    hb = ax.hist2d(boxes["cx"], boxes["cy"], bins=40, cmap="Blues", norm=LogNorm())
    ax.invert_yaxis(); ax.set_xlabel("Tâm x (chuẩn hóa)"); ax.set_ylabel("Tâm y (chuẩn hóa)")
    ax.set_title("Vị trí tâm xe trong ảnh"); fig.colorbar(hb[3], ax=ax, label="Số khung (thang log)")
    fig.tight_layout(); fig.savefig(OUT / "fig_box_center_heatmap.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = ["car", "motorcycle", "truck", "bus", "tổng"]
    ax.set_xticks(range(5), labels, rotation=45, ha="right"); ax.set_yticks(range(5), labels)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("Tương quan số xe theo lớp (mỗi ảnh)"); fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(OUT / "fig_correlation.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3))
    for c in order:
        sub = boxes[boxes["class"] == c]
        med = sub.groupby(pd.cut(sub["cy"], bins=np.linspace(0, 1, 11), include_lowest=True),
                          observed=True)["rel_area"].median() * 100
        ax.plot(np.linspace(0.05, 0.95, 10)[:len(med)], med.values, marker="o", ms=3, label=c, color=COLORS[c])
    ax.set_yscale("log"); ax.set_xlabel("Vị trí dọc của tâm xe (0 = mép trên, 1 = mép dưới)")
    ax.set_ylabel("Diện tích trung vị (% ảnh)"); ax.legend(frameon=False, ncol=4)
    ax.set_title("Xe càng gần mép dưới (gần camera) càng to")
    fig.tight_layout(); fig.savefig(OUT / "fig_size_vs_position.png"); plt.close(fig)

    print(json.dumps(quality, indent=2, ensure_ascii=False))
    print(json.dumps({k: summary[k] for k in ["boxes_total", "class_share_train_pct", "objects_per_image",
                                              "short_side_640_median", "images_with_class_pct",
                                              "corr_cy_vs_rel_area_spearman"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
