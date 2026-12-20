# scripts/download_and_extract.py

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def download_youtube(url):
    yt = YouTube(url)
    name = yt.title.replace(" ", "_").replace("/", "_")
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    # [수정] 영상마다 새 모델을 만들어서, 이전 영상의 추적 상태가 다음 영상에 섞이지 않게 함
    pose_model = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()
    pose_model.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")

TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos")

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv")


def process_folder(video_root, keypoint_root):
    """
    video_root/<class_name>/*.mp4  ->  keypoint_root/<class_name>/*.npz
    (p2_create_dataset.py expects one sub-folder per class)
    """
    if not os.path.isdir(video_root):
        print(f"(skip) folder not found: {video_root}")
        return

    for class_name in sorted(os.listdir(video_root)):
        class_path = os.path.join(video_root, class_name)
        if not os.path.isdir(class_path):
            continue

        out_dir = os.path.join(keypoint_root, class_name)
        os.makedirs(out_dir, exist_ok=True)

        for fname in sorted(os.listdir(class_path)):
            if not fname.lower().endswith(VIDEO_EXTS):
                continue
            name = os.path.splitext(fname)[0]
            print(f"\n[{class_name}] {fname}")
            extract_3d_keypoints(os.path.join(class_path, fname), out_dir, name)


def main():
    # 1) Training videos : data/raw_videos/<class>/*.mp4
    process_folder(RAW_VIDEO_DIR, RAW_KEYPOINT_DIR)

    # 2) Test (unseen) videos : data/test_videos/<class>/*.mp4
    process_folder(TEST_VIDEO_DIR, RAW_TEST_DIR)

    # (Original YouTube example - not needed for your own videos)
    # url_list=["https://youtube.com/shorts/4cXq-NPj4Gc?si=RQGn3DKUdBlmh-2Y"]
    # for url in url_list:
    #     video_path, name = download_youtube(url)
    #     extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)

if __name__ == "__main__":
    main()
