"""p13_figures.py — 보고서용 그림 (실험 비교 막대, 프레임 섞기 결과, 혼동행렬 모음)."""
import sys, csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR
OUT = RESULTS_DIR / "figures"; OUT.mkdir(parents=True, exist_ok=True)
BLUE, GRAY, RED = "#0B5FC1", "#A9B4C2", "#D64545"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

rows = list(csv.DictReader(open(RESULTS_DIR / "experiments" / "summary.csv")))
names = {"E0_baseline_mlp": "E0\nbaseline MLP", "E1_postproc": "E1\n+post-proc", "E2_mirror": "E2\n+mirror aug",
         "E3_cnn": "E3\n1D-CNN", "E4_cnn_more_data": "E4*\nCNN + 9 videos"}
rows = [r for r in rows if r["name"] in names]
x = np.arange(len(rows)); w = 0.38
fig, ax = plt.subplots(figsize=(8, 3.6))
v = [float(r["val_acc"]) * 100 for r in rows]; vs = [float(r["val_std"]) * 100 for r in rows]
t = [float(r["test_window_acc"]) * 100 for r in rows]; ts = [float(r["test_window_std"]) * 100 for r in rows]
b1 = ax.bar(x - w/2, v, w, yerr=vs, color=GRAY, label="validation (leave-one-angle-out)", capsize=3, error_kw={"lw": .8})
b2 = ax.bar(x + w/2, t, w, yerr=ts, color=BLUE, label="test (friend, 6 videos)", capsize=3, error_kw={"lw": .8})
for b, val in list(zip(b1, v)) + list(zip(b2, t)):
    ax.text(b.get_x() + b.get_width()/2, 4, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="#55606E", ec="none") if b is b1[2] else None)
b1[2].set_hatch("///"); b1[2].set_edgecolor("white")
ax.set_xticks(x); ax.set_xticklabels([names[r["name"]] for r in rows]); ax.set_ylim(0, 105); ax.set_ylabel("window accuracy (%)")
ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2, bbox_to_anchor=(0, 1.13))
fig.tight_layout(); fig.savefig(OUT / "experiments_bar.png", dpi=200)

# frame shuffle
txt = (RESULTS_DIR / "analysis" / "frame_shuffle.txt").read_text().splitlines()
vals = {}
for line in txt:
    m, rest = line.split(":", 1)
    vals[m] = [float(p.split()[1].rstrip("%")) for p in rest.split("|")]
fig, ax = plt.subplots(figsize=(5.2, 3.2))
lab = ["original order", "shuffled", "reversed"]; cols = [BLUE, "#E8A33D", "#6FA8DC"]
for i, (m, vv) in enumerate(vals.items()):
    for j, val in enumerate(vv):
        b = ax.bar(i + (j - 1) * 0.26, val, 0.24, color=cols[j], label=lab[j] if i == 0 else None)
        ax.text(i + (j - 1) * 0.26, val + .3, f"{val:.1f}", ha="center", fontsize=8)
ax.set_xticks([0, 1]); ax.set_xticklabels(["MLP (E0)", "1D-CNN (E3)"])
ax.set_ylabel("test window accuracy (%)"); ax.set_ylim(90, 101.5)
ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
ax.set_title("Shuffling the 30 frames inside each test window", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "frame_shuffle.png", dpi=200)

# confusion matrices montage
import matplotlib.image as mpimg
fig, axs = plt.subplots(1, 3, figsize=(12, 3.9))
for ax, n in zip(axs, ["E0_baseline_mlp", "E3_cnn", "E4_cnn_more_data"]):
    ax.imshow(mpimg.imread(RESULTS_DIR / "experiments" / f"{n}_confusion_matrix.png")); ax.axis("off")
fig.tight_layout(); fig.savefig(OUT / "confusion_E0_E3_E4.png", dpi=170)
print("ok")
