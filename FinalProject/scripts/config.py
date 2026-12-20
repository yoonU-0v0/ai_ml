"""
공통 설정. 여기 한 곳만 바꾸면 p2 / p4 / p5가 같이 따라간다.

USE_CLEAN = True  : p1_3_clean_keypoints.py로 후처리한 키포인트로 학습·평가
USE_CLEAN = False : p1이 뽑은 원본(raw) 키포인트 그대로 학습·평가 (교수님 기본 파이프라인)
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

USE_CLEAN = True

RAW_TRAIN_DIR = ROOT / "data" / "raw_keypoints"          # p1 결과 (학습용)
RAW_TEST_DIR = ROOT / "data" / "test_keypoints"          # p1 결과 (테스트용)
CLEAN_TRAIN_DIR = ROOT / "data" / "clean_keypoints"      # p1_3 결과 (학습용)
CLEAN_TEST_DIR = ROOT / "data" / "clean_test_keypoints"  # p1_3 결과 (테스트용)

TRAIN_KEYPOINT_DIR = CLEAN_TRAIN_DIR if USE_CLEAN else RAW_TRAIN_DIR
TEST_KEYPOINT_DIR = CLEAN_TEST_DIR if USE_CLEAN else RAW_TEST_DIR

DATASET_DIR = ROOT / "data" / "dataset"
MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
RESULTS_DIR = ROOT / "results"

SEQ_LENGTH = 30
STRIDE = 15
