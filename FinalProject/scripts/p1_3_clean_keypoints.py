"""
p1_3_clean_keypoints.py  —  과제 3에서 만든 추가 후처리를 기말 데이터 전체에 적용

  1) Gap filling   : 사람이 검출되지 않아 빠진 프레임을 앞뒤 값으로 선형 보간
  2) Smoothing     : Savitzky-Golay 필터 (window 9 ≈ 0.3 s, 2차)로 관절 떨림 제거
  3) Foot grounding: 뒤꿈치(29, 30) + 발끝(31, 32) 중 가장 낮은 점을 바닥(y = 0)으로

입력 : data/raw_keypoints/<class>/*.npz,  data/test_keypoints/<class>/*.npz   (p1 결과)
출력 : data/clean_keypoints/<class>/*.npz, data/clean_test_keypoints/<class>/*.npz
       → p1과 같은 형식(frame, landmark, x, y, z, visibility)이라 p2 / p4 / p5가 그대로 읽음

실행 : final_project 폴더에서  python scripts/p1_3_clean_keypoints.py
"""

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from config import RAW_TRAIN_DIR, RAW_TEST_DIR, CLEAN_TRAIN_DIR, CLEAN_TEST_DIR

SMOOTH_WINDOW = 9
SMOOTH_POLYORDER = 2
FOOT_JOINTS = [29, 30, 31, 32]


def load_with_frames(npz_path):
    data = np.load(npz_path, allow_pickle=True)["data"]
    if len(data) == 0:
        return None, None, None
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    frames, pts, vis = [], [], []
    for f, g in df.groupby("frame"):
        g = g.sort_values("landmark")
        p = g[["x", "y", "z"]].to_numpy(dtype=np.float64)
        if p.shape == (33, 3):
            frames.append(int(f))
            pts.append(p)
            vis.append(g["visibility"].to_numpy(dtype=np.float64))
    if not frames:
        return None, None, None
    return np.asarray(frames), np.asarray(pts), np.asarray(vis)


def fill_gaps(frames, arr):
    full = np.arange(frames[0], frames[-1] + 1)
    out = np.empty((len(full),) + arr.shape[1:])
    flat_in = arr.reshape(len(arr), -1)
    flat_out = out.reshape(len(full), -1)
    for k in range(flat_in.shape[1]):
        flat_out[:, k] = np.interp(full, frames, flat_in[:, k])
    return full, out


def smooth(seq):
    T = len(seq)
    if T <= SMOOTH_POLYORDER + 1:
        return seq.copy()
    w = min(SMOOTH_WINDOW, T if T % 2 == 1 else T - 1)
    return savgol_filter(seq, window_length=w, polyorder=SMOOTH_POLYORDER, axis=0)


def ground(seq):
    out = seq.copy()
    out[:, :, 1] -= out[:, FOOT_JOINTS, 1].min(axis=1)[:, None]
    return out


def save_npz(path, motion, vis):
    T = len(motion)
    data = np.column_stack([
        np.repeat(np.arange(T), 33),
        np.tile(np.arange(33), T),
        motion.reshape(-1, 3),
        vis.reshape(-1),
    ])
    np.savez(path, data=data)


def process(src_root, dst_root):
    if not src_root.is_dir():
        print(f"(skip) folder not found: {src_root}")
        return
    for class_dir in sorted(p for p in src_root.iterdir() if p.is_dir()):
        out_dir = dst_root / class_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(class_dir.glob("*.npz")):
            frames, pts, vis = load_with_frames(path)
            if frames is None:
                print(f"  (skip) no person detected: {class_dir.name}/{path.name}")
                continue
            full, pts_f = fill_gaps(frames, pts)
            _, vis_f = fill_gaps(frames, vis)
            clean = ground(smooth(pts_f))
            save_npz(out_dir / path.name, clean, vis_f)
            miss = len(full) - len(frames)
            print(f"  {class_dir.name}/{path.name}: {len(full)} frames "
                  f"({miss} missing → interpolated)")


def main():
    print("[train]")
    process(RAW_TRAIN_DIR, CLEAN_TRAIN_DIR)
    print("[test]")
    process(RAW_TEST_DIR, CLEAN_TEST_DIR)
    print("\nDone. 다음: python scripts/p2_create_dataset.py")


if __name__ == "__main__":
    main()
