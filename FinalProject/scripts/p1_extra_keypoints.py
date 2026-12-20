"""p1_extra_keypoints.py — 평가 이후 추가 촬영한 영상(data/raw_videos_extra/<class>/*.mp4)을 키포인트로 바꾼다.
p1_create_raw_keypoints.py의 extract_3d_keypoints를 그대로 쓴다. 결과: data/raw_keypoints_extra/<class>/*.npz"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from p1_create_raw_keypoints import extract_3d_keypoints, process_folder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if __name__ == "__main__":
    process_folder(os.path.join(ROOT, "data", "raw_videos_extra"), os.path.join(ROOT, "data", "raw_keypoints_extra"))
