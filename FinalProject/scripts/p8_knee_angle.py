"""p8_knee_angle.py — 라벨 기준(런지 = 두 무릎이 비대칭으로 굽음) 검증: 무릎 각도(엉덩이-무릎-발목)를 계산해 클래스별로 비교."""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RAW_TRAIN_DIR, RAW_TEST_DIR, RESULTS_DIR
EXTRA_TRAIN_DIR = RAW_TRAIN_DIR.parent / "raw_keypoints_extra"
from p2_create_dataset import load_raw_keypoints

CLASSES = ["jumping_jack", "lunge", "squat"]
OUT = RESULTS_DIR / "analysis"; OUT.mkdir(parents=True, exist_ok=True)

def angle(a, b, c):
    u, v = a - b, c - b
    cos = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

def knees(m):
    return angle(m[:, 23], m[:, 25], m[:, 27]), angle(m[:, 24], m[:, 26], m[:, 28])

def main(roots):
    rows, ex = [], {}
    for root in roots:
        for c in CLASSES:
            for p in sorted((root / c).glob("*.npz")):
                m = load_raw_keypoints(p)
                L, R = knees(m)
                low = np.minimum(L, R) < 130            # 무릎을 굽힌 프레임만
                asym = np.abs(L - R)[low] if low.sum() >= 10 else np.abs(L - R)
                rows.append((c, p.stem, np.median(asym), np.percentile(np.minimum(L, R), 5)))
                ex.setdefault(c, (p.stem, L, R))
    with open(OUT / "knee_angle_summary.csv", "w") as f:
        f.write("class,video,median_asym_deg_bent,min_knee_angle_p5\n")
        for r in rows: f.write(f"{r[0]},{r[1]},{r[2]:.1f},{r[3]:.1f}\n")
    for c in CLASSES:
        a = [r[2] for r in rows if r[0] == c]; k = [r[3] for r in rows if r[0] == c]
        print(f"{c:13s} 굽힌 프레임의 좌우 무릎 각도 차(중앙값) {np.mean(a):5.1f}° (영상별 {min(a):.0f}~{max(a):.0f}) | 가장 굽혔을 때 무릎 각도 {np.mean(k):.0f}°")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, c in zip(axs, ["squat", "lunge"]):
        n, L, R = ex[c]; t = np.arange(len(L)) / 30
        ax.plot(t, L, label="left knee", lw=1.2); ax.plot(t, R, label="right knee", lw=1.2)
        ax.axhline(90, color="gray", ls=":", lw=1); ax.set_title(f"{c} ({n})", fontsize=10)
        ax.set_xlabel("time (s)"); ax.set_xlim(0, min(t[-1], 12))
    axs[0].set_ylabel("knee angle (deg)"); axs[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "knee_angle_squat_vs_lunge.png", dpi=150)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for i, c in enumerate(CLASSES):
        for front in (True, False):
            a = [r[2] for r in rows if r[0] == c and ("front" in r[1]) == front]
            ax.scatter(np.full(len(a), i + (-.12 if front else .12)), a, s=42, alpha=.8, marker="o" if front else "^",
                       color="#0B5FC1" if front else "#E8A33D", label=("front" if front else "45°") if i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels(CLASSES); ax.set_ylabel("|left − right| knee angle (deg)\nmedian over bent frames")
    ax.set_title("Knee asymmetry per video (all 24 videos)", fontsize=10); ax.legend(fontsize=8, frameon=False)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "knee_asymmetry_per_video.png", dpi=150)

if __name__ == "__main__":
    main([RAW_TRAIN_DIR, EXTRA_TRAIN_DIR, RAW_TEST_DIR])
