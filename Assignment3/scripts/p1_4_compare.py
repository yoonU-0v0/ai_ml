"""
p1_4_compare.py  (Results & Analysis + Bonus: visualization)

처리 전 / 교수님 후처리(p1_2) / 추가 후처리(p1_3) 를 비교하는 그래프와 영상을 만든다.

입력 : data/processed/<name>_raw.npy, _target.npy   (p1_2 결과)
       data/processed/<name>_frames.npy, _smooth.npy (p1_3 결과)
출력 : data/processed/compare/<name>_1_height.png        골반·발 높이 그래프
       data/processed/compare/<name>_2_jitter.png        떨림(jitter) 수치 비교
       data/processed/compare/<name>_3_side_by_side.mp4  3D 스켈레톤 3개 나란히 재생

실행 : final_project 폴더에서  python scripts/p1_4_compare.py
       (영상이 오래 걸리면 MAKE_VIDEO = False 로 그래프만 먼저 확인)
"""

import os
from glob import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(PROC_DIR, "compare")
os.makedirs(OUT_DIR, exist_ok=True)

FPS = 30
MAKE_VIDEO = True

L_HIP, R_HIP = 23, 24
L_HEEL, R_HEEL = 29, 30
L_TOE, R_TOE = 31, 32

# MediaPipe Pose 33 관절 연결선 (얼굴은 코-눈-귀만)
BONES = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21), (17, 19), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]

COLORS = {"raw": "#9a9a9a", "target": "#e07b39", "smooth": "#2f6db5"}
NAMES = {
    "raw": "Raw (MediaPipe)",
    "target": "Provided post-processing (p1_2)",
    "smooth": "+ Gap fill & smoothing (p1_3)",
}


def pelvis_y(seq):
    return (seq[:, L_HIP, 1] + seq[:, R_HIP, 1]) / 2


def jitter(seq, frames=None):
    """
    떨림 지표: 관절 위치의 2차 차분(=프레임당 가속도) 크기의 평균.
    값이 작을수록 부드러운 움직임. frames를 주면 연속된 프레임끼리만 계산.
    """
    acc = seq[2:] - 2 * seq[1:-1] + seq[:-2]            # (T-2, 33, 3)
    mag = np.linalg.norm(acc, axis=2)                    # (T-2, 33)
    if frames is not None:
        ok = (frames[2:] - frames[:-2]) == 2             # 중간에 빠진 프레임 없는 구간만
        mag = mag[ok]
    return mag.mean()


def plot_height(base, raw, target, smooth, frames):
    t_det = frames / FPS
    t_full = (frames[0] + np.arange(len(smooth))) / FPS

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)

    ax = axes[0]
    ax.plot(t_det, pelvis_y(raw), color=COLORS["raw"], lw=1.4, label=NAMES["raw"])
    ax.plot(t_det, pelvis_y(target), color=COLORS["target"], lw=1.4, label=NAMES["target"])
    ax.plot(t_full, pelvis_y(smooth), color=COLORS["smooth"], lw=2, label=NAMES["smooth"])
    ax.set_ylabel("Pelvis height (m)")
    ax.set_title("Pelvis height: fixed at 0 in raw data, moves up/down after grounding")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(t_det, raw[:, L_TOE, 1], color=COLORS["raw"], lw=1.4, label="Raw: left toe")
    ax.plot(t_det, target[:, L_TOE, 1], color=COLORS["target"], lw=1.4, label="p1_2: left toe")
    ax.plot(t_full, smooth[:, L_TOE, 1], color=COLORS["smooth"], lw=2, label="p1_3: left toe")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("Left toe height (m)")
    ax.set_xlabel("Time (s)")
    ax.set_title("Foot height: floats with the pelvis in raw data, stays on the floor after")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, f"{base}_1_height.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  saved → {out}")


def plot_jitter(base, raw, target, smooth, frames):
    vals = [jitter(raw, frames), jitter(target, frames), jitter(smooth)]
    keys = ["raw", "target", "smooth"]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar([NAMES[k] for k in keys], [v * 1000 for v in vals],
                  color=[COLORS[k] for k in keys])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v * 1000:.2f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean joint acceleration (mm / frame²)")
    ax.set_title("Jitter (lower = smoother)")
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, f"{base}_2_jitter.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  saved → {out}")
    return dict(zip(keys, vals))


def clamp_count(raw):
    """p1_2에서 발끝 기준으로 맞춘 뒤 바닥 아래(-)라서 강제로 0이 된 관절 값의 개수."""
    ground = np.minimum(raw[:, L_TOE, 1], raw[:, R_TOE, 1])
    below = (raw[:, :, 1] - ground[:, None]) < 0
    return int(below.sum()), int(below.any(axis=1).sum())


def make_video(base, raw, target, smooth, frames):
    full = frames[0] + np.arange(len(smooth))
    idx_of = {f: i for i, f in enumerate(frames)}
    panels = [("raw", raw), ("target", target), ("smooth", smooth)]

    def limits(seq):
        lo, hi = seq.reshape(-1, 3).min(0), seq.reshape(-1, 3).max(0)
        c, r = (lo + hi) / 2, (hi - lo).max() / 2 * 1.1
        return c, r

    lims = {k: limits(s) for k, s in panels}

    fig = plt.figure(figsize=(13.5, 5), dpi=80)
    axes = [fig.add_subplot(1, 3, i + 1, projection="3d") for i in range(3)]
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9, wspace=0)

    out = os.path.join(OUT_DIR, f"{base}_3_side_by_side.mp4")
    writer = imageio.get_writer(out, fps=FPS, macro_block_size=1)
    print(f"  rendering {len(full)} frames ...")

    for t, f in enumerate(full):
        for ax, (key, seq) in zip(axes, panels):
            ax.cla()
            c, r = lims[key]
            ax.set_xlim(c[0] - r, c[0] + r)
            ax.set_ylim(c[2] - r, c[2] + r)
            ax.set_zlim(c[1] - r, c[1] + r)
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=12, azim=-70)
            ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
            ax.set_title(NAMES[key], fontsize=10, color=COLORS[key])

            # y = 0 평면 (raw에서는 골반 높이, 나머지는 바닥)
            gx, gz = np.meshgrid([c[0] - r, c[0] + r], [c[2] - r, c[2] + r])
            ax.plot_surface(gx, gz, np.zeros_like(gx), alpha=0.12, color="k")

            if key == "smooth":
                pose = seq[t]
            elif f in idx_of:
                pose = seq[idx_of[f]]
            else:
                ax.text2D(0.5, 0.5, "NOT DETECTED", transform=ax.transAxes,
                          ha="center", color="red", fontsize=12)
                continue

            for a, b in BONES:
                ax.plot([pose[a, 0], pose[b, 0]], [pose[a, 2], pose[b, 2]],
                        [pose[a, 1], pose[b, 1]], color=COLORS[key], lw=2)
            ax.scatter(pose[:, 0], pose[:, 2], pose[:, 1], s=5, color="k")

        fig.suptitle(f"{base}   frame {f}   ({f / FPS:.2f} s)", fontsize=10)
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        writer.append_data(img)

    writer.close()
    plt.close(fig)
    print(f"  saved → {out}")


def main():
    bases = sorted(os.path.basename(p)[:-len("_target.npy")]
                   for p in glob(os.path.join(PROC_DIR, "*_target.npy")))
    if not bases:
        print("data/processed/ 에 결과가 없습니다. p1_2 → p1_3 순서로 먼저 실행하세요.")
        return

    for base in bases:
        need = [f"{base}_{s}.npy" for s in ("raw", "target", "frames", "smooth")]
        if not all(os.path.exists(os.path.join(PROC_DIR, n)) for n in need):
            print(f"(skip) {base}: p1_3 결과가 없습니다.")
            continue

        raw, target, frames, smooth = (
            np.load(os.path.join(PROC_DIR, n), allow_pickle=True).astype(np.float64)
            for n in need
        )
        frames = frames.astype(int)
        print(f"\n[{base}]")

        plot_height(base, raw, target, smooth, frames)
        jit = plot_jitter(base, raw, target, smooth, frames)
        n_vals, n_frames = clamp_count(raw)

        n_total = len(smooth)
        print("\n  ===== 보고서용 수치 =====")
        print(f"  전체 프레임 {n_total}, 검출 {len(frames)}, 누락 {n_total - len(frames)} "
              f"({(n_total - len(frames)) / n_total:.1%})")
        print(f"  p1_2 clamp: {n_frames}개 프레임에서 관절 값 {n_vals}개가 강제로 0이 됨")
        print(f"  jitter (mm/frame²): raw {jit['raw'] * 1000:.2f} | "
              f"p1_2 {jit['target'] * 1000:.2f} | p1_3 {jit['smooth'] * 1000:.2f}")
        if jit["raw"] > 0:
            print(f"  → p1_3은 raw 대비 떨림 {1 - jit['smooth'] / jit['raw']:.0%} 감소")

        if MAKE_VIDEO:
            make_video(base, raw, target, smooth, frames)

    print("\nDone.")


if __name__ == "__main__":
    main()
