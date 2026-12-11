"""Vẽ đường học của lần huấn luyện chính (runs/vehicle_v1_yolo26s/results.csv).

    python ds_project/04_plot_training.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "runs/vehicle_v1_yolo26s/results.csv")
df.columns = [c.strip() for c in df.columns]
best = df.loc[df["metrics/mAP50-95(B)"].idxmax()]

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 2.8))
a1.plot(df.epoch, df["train/box_loss"], label="train box", color="#2a6fdb")
a1.plot(df.epoch, df["val/box_loss"], label="val box", color="#2a6fdb", ls="--")
a1.plot(df.epoch, df["train/cls_loss"], label="train cls", color="#e07b00")
a1.plot(df.epoch, df["val/cls_loss"], label="val cls", color="#e07b00", ls="--")
a1.set_xlabel("Epoch"); a1.set_ylabel("Loss"); a1.legend(frameon=False, fontsize=7); a1.set_title("Hàm mất mát")
a2.plot(df.epoch, df["metrics/mAP50(B)"], label="mAP@50", color="#2a6fdb")
a2.plot(df.epoch, df["metrics/mAP50-95(B)"], label="mAP@50–95", color="#9dbdf0")
a2.axvline(best.epoch, color="gray", ls=":", lw=1)
a2.text(best.epoch - 1, 0.05, f"tốt nhất: epoch {int(best.epoch)}", ha="right", fontsize=7, color="gray")
a2.set_ylim(0, 1); a2.set_xlabel("Epoch"); a2.legend(frameon=False, fontsize=7); a2.set_title("Điểm trên validation")
fig.tight_layout(); fig.savefig(ROOT / "ds_project/outputs/fig_training_curve.png"); plt.close(fig)
print("best epoch", int(best.epoch), "time (s)", float(df["time"].iloc[-1]))
