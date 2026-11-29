"""
p1_3_extra_post_processing.py  (Bonus: additional post-processing)

교수님 p1_2_post_processing.py 는 건드리지 않고, 추가 후처리 3가지를 별도로 적용한다.

  1) Gap filling   : 사람이 검출되지 않아 빠진 프레임을 앞뒤 프레임으로 선형 보간
  2) Smoothing     : Savitzky-Golay 필터로 관절 좌표의 시간축 떨림(jitter) 제거
  3) Foot grounding: 발끝(31,32)뿐 아니라 뒤꿈치(29,30)까지 포함해서 가장 낮은 점을 바닥(0)으로
                     -> p1_2의 clamp(np.maximum) 때문에 발 모양이 찌그러지는 문제를 피함

입력 : data/raw_keypoints/*.npz            (p1 결과, p1_2와 같은 위치)
출력 : data/processed/<name>_frames.npy    검출된 프레임 번호 (비교용)
       data/processed/<name>_smooth.npy    (T_full, 33, 3) 최종 결과
       data/processed/<name>_smooth.csv    Unity용 CSV (p1_2와 같은 형식)

실행 : final_project 폴더에서  python scripts/p1_3_extra_post_processing.py
"""

import os
from glob import glob

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT_DIR, exist_ok=True)

# ---- 설정값 (보고서에 그대로 적으면 됨) ----
SMOOTH_WINDOW = 9      # 프레임 수 (홀수). 30fps 기준 약 0.3초
SMOOTH_POLYORDER = 2   # 창 안에서 2차 곡선으로 근사
FOOT_JOINTS = [29, 30, 31, 32]  # 왼/오 뒤꿈치, 왼/오 발끝


def load_raw_with_frames(npz_path):
    """
    p1_2의 load_raw_keypoints와 같지만, 프레임 번호도 같이 돌려준다.
    return: frames (N,), pts (N, 33, 3)   N = 사람이 검출된 프레임 수
    """
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])

    frames, pts_seq = [], []
    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x", "y", "z"]].to_numpy(dtype=np.float64)
        if pts.shape == (33, 3):
            frames.append(int(f))
            pts_seq.append(pts)
    return np.asarray(frames), np.asarray(pts_seq)


def fill_missing_frames(frames, pts):
    """
    1) Gap filling
    검출된 프레임(frames)만 있는 데이터를 0 ~ 마지막 프레임까지 빈칸 없이 채운다.
    빠진 프레임은 앞뒤 값을 선형 보간 (np.interp).
    """
    full_frames = np.arange(frames[0], frames[-1] + 1)
    filled = np.empty((len(full_frames), 33, 3))
    for j in range(33):
        for c in range(3):
            filled[:, j, c] = np.interp(full_frames, frames, pts[:, j, c])
    n_missing = len(full_frames) - len(frames)
    return full_frames, filled, n_missing


def smooth_sequence(seq, window=SMOOTH_WINDOW, polyorder=SMOOTH_POLYORDER):
    """
    2) Smoothing
    각 관절의 x, y, z를 시간축(axis=0)으로 Savitzky-Golay 필터링.
    이동평균과 달리 무릎이 가장 깊이 굽혀지는 순간 같은 '꼭짓점'을 덜 뭉갠다.
    """
    T = seq.shape[0]
    if T <= polyorder + 1:
        return seq.copy()
    w = min(window, T if T % 2 == 1 else T - 1)  # 영상이 짧으면 창 크기 줄이기
    return savgol_filter(seq, window_length=w, polyorder=polyorder, axis=0)


def ground_feet(seq):
    """
    3) Foot grounding (p1_2 방식의 개선판)
    프레임마다 발 관절 4개(뒤꿈치+발끝) 중 가장 낮은 y를 0으로 맞춘다.
    가장 낮은 발 관절이 정확히 0이 되므로 clamp가 필요 없다.
    """
    out = seq.copy()
    ground = out[:, FOOT_JOINTS, 1].min(axis=1)   # (T,)
    out[:, :, 1] -= ground[:, None]
    return out


def export_unity_csv(motion, output_path):
    """p1_2의 export_unity_csv와 같은 형식 (frame, landmark, x, y, z, visibility)."""
    T = motion.shape[0]
    frame_col = np.repeat(np.arange(T), 33)
    lm_col = np.tile(np.arange(33), T)
    flat = motion.reshape(-1, 3)
    df = pd.DataFrame({
        "frame": frame_col, "landmark": lm_col,
        "x": flat[:, 0], "y": flat[:, 1], "z": flat[:, 2],
        "visibility": 1.0,
    })
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"  Unity CSV saved → {output_path}")


def main():
    paths = sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, "*.npz")))
    print(f"Found {len(paths)} raw keypoint files in {RAW_KEYPOINTS_DIR}")
    if not paths:
        print("→ p1을 먼저 실행해서 data/raw_keypoints/ 안에 .npz를 만들어 주세요.")
        return

    for path in paths:
        base = os.path.splitext(os.path.basename(path))[0]
        print(f"\n[{base}]")

        frames, pts = load_raw_with_frames(path)
        if len(frames) == 0:
            print("  (skip) 사람이 한 번도 검출되지 않았습니다.")
            continue

        full_frames, filled, n_missing = fill_missing_frames(frames, pts)
        print(f"  frames: {len(full_frames)} total, {len(frames)} detected, "
              f"{n_missing} missing ({n_missing / len(full_frames):.1%}) → interpolated")

        smoothed = smooth_sequence(filled)
        final = ground_feet(smoothed)

        np.save(os.path.join(OUT_DIR, f"{base}_frames.npy"), frames)
        np.save(os.path.join(OUT_DIR, f"{base}_smooth.npy"), final)
        print(f"  Saved → {base}_smooth.npy  shape={final.shape}")
        export_unity_csv(final, os.path.join(OUT_DIR, f"{base}_smooth.csv"))

    print("\nDone. 다음: python scripts/p1_4_compare.py")


if __name__ == "__main__":
    main()
