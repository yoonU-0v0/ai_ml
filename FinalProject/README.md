# Video-based Human Action Recognition: Squat · Lunge · Jumping Jack

인공지능과머신러닝 (2026-2) 01분반 기말 프로젝트 · 윤형주 (20242681)

스마트폰으로 찍은 운동 영상에서 MediaPipe로 3D 관절 좌표를 뽑고, PyTorch 1D-CNN으로 **스쿼트 / 런지 / 점핑잭**을 분류합니다.
베이스라인(교수님 제공 MLP)과 비교하는 실험 E0 ~ E4가 모두 이 폴더의 스크립트로 다시 나옵니다.

## 1. 설치 (Python 버전과 설치 명령)

```bash
conda create -n ai_ml_final python=3.10
conda activate ai_ml_final
pip install -r requirements.txt
```

모든 명령은 이 README가 있는 `FinalProject/` 폴더에서 실행합니다.

## 데이터

원본 영상은 올리지 않았고, MediaPipe로 뽑은 키포인트(`.npz`, 프레임 × 33관절 × xyz)만 들어 있습니다. **라벨 = 폴더 이름**입니다.

| 폴더 | 내용 | 클래스당 |
|---|---|---|
| `data/raw_keypoints/` | 학습 ①②③: 본인, 장소 A·B, 정면 · 왼45° · 오45° | 3 |
| `data/raw_keypoints_extra/` | 학습 ④⑤⑥ (평가 이후 추가): 새 인물 P2(정면·왼45°), P3(오45°), 장소 C | 3 |
| `data/test_keypoints/` | 테스트: 학습에 없는 친구, 정면 · 45° (학습·검증에 쓰지 않음) | 2 |
| `data/clean_keypoints/`, `data/clean_test_keypoints/` | 후처리한 키포인트 (실험 E1) | |

## 2. 학습 · 실험 명령 (다시 실행하는 순서)

| 순서 | 명령 | 하는 일 |
|---|---|---|
| 1 | `python scripts/p1_create_raw_keypoints.py` | 영상 → 3D 키포인트 (`data/raw_videos`, `data/test_videos`에 영상이 있을 때만. 결과는 이미 포함) |
| 1-1 | `python scripts/p1_extra_keypoints.py` | 추가 영상 → 키포인트 (`data/raw_videos_extra`, 결과는 이미 포함) |
| 2 | `python scripts/p1_3_clean_keypoints.py` | 후처리: 빈 프레임 보간 + Savitzky-Golay 스무딩 + 발바닥 맞추기 (E1용) |
| 3 | `python scripts/p6_experiments.py` | **실험 E0 ~ E4** (각도 빼기 검증 + 테스트, 시드 5개) → `results/experiments/` |
| 4 | `python scripts/p8_knee_angle.py` | 라벨 기준 검증: 좌우 무릎 각도 차이 → `results/analysis/` |
| 5 | `python scripts/p9_shuffle.py` | 테스트 창의 프레임 순서를 섞었을 때 정확도 |
| 6 | `python scripts/p10_new_sessions.py` | 추가 영상으로 E0·E3 재테스트, 사람 하나 빼고 검증 |
| 7 | `python scripts/p11_train_final.py` | **최종 모델 학습** → `checkpoints/final_cnn.pth` + 테스트 결과 |
| 8 | `python scripts/p13_figures.py` | 보고서 그림 → `results/figures/` |
| 9 | `python scripts/p16_export_viewer.py` | 결과 탐색 웹페이지 데이터 → `viewer/data.js` |

교수님 베이스라인 흐름(`p2_create_dataset.py` → `p3_train_mlp.py` → `p5_evaluate.py`)도 그대로 들어 있습니다.

## 3. 데모 실행 방법

```bash
# 키포인트 파일 하나를 최종 모델로 예측 (창별 예측 + 영상 예측)
python scripts/p15_predict.py data/test_keypoints/squat/squat_test_02_45.npz

# 데모 영상 만들기 (테스트 영상 파일이 data/test_videos/ 에 있어야 함)
python scripts/p12_image_landmarks.py data/demo_landmarks data/test_videos/*/*.mp4
python scripts/p14_demo_video.py          # → demo/demo.mp4
```

데모 영상에는 예측 클래스, 정답/오답, 세 클래스 확률, 30프레임 창별 예측 타임라인이 표시됩니다.

### 결과 탐색 웹페이지 (`viewer/`)

데모 영상을 처음부터 보지 않아도 되도록, 같은 결과를 눌러 가며 보는 페이지입니다. 영상 대신 3D 키포인트 뼈대만 씁니다.

- 온라인: https://yoonu-0v0.github.io/ai_ml/FinalProject/viewer/
- 로컬: `viewer/index.html`을 브라우저로 열기 (인터넷 없이도 동작, 글꼴만 기본 글꼴로 바뀜)
- 데이터 다시 만들기: `python scripts/p16_export_viewer.py` → `viewer/data.js`

모델(E0 · E3 · E4)을 바꿔 가며 같은 영상을 비교하고, 오답 목록이나 혼동 행렬 칸을 누르면 그 창으로 이동합니다. 창마다 세 클래스 확률, 좌우 무릎 각도, 키포인트로 계산한 오답 이유가 나옵니다.

## 4. 결과 요약

모델 입력 `(30, 99)` = 30프레임 × 33관절 × xyz. 최종 모델은 1D-CNN: Conv1d(99→64, k5) → ReLU → Conv1d(64→64, k5) → ReLU → 시간 평균 풀링 → Linear(64→3). Adam lr 0.001, batch 16, 30 epoch, 시드 0~4 평균.

| 실험 | 바꾼 것 | 검증 (각도 빼기) | 테스트 (친구 6개, 창 단위) |
|---|---|---|---|
| E0 | 베이스라인 MLP (학습 9개) | 79.6% | 95.8% |
| E1 | + 후처리 | 82.9% | 94.3% (채택 안 함) |
| E2 | + 좌우 반전 증강 | 100% (검증 누수) | 95.3% (기각) |
| E3 | 1D-CNN | 79.3% | 97.2% |
| **E4** | **+ 새 인물 2명 영상 9개 (평가 이후)** | 63.0%* | **99.3%** |

\* E4는 fold에 처음 보는 사람이 섞여 기준이 달라짐. 사람 하나 빼고 검증: P2 82.2%, P3 69.8%.

- 가장 많이 헷갈린 쌍: 스쿼트 → 런지 (8 → 5 → 1창). 45°에서 다리가 깊이 방향으로 겹쳐 무릎 키포인트가 흐려지는 것이 주원인.
- 프레임 순서를 섞어도 정확도가 거의 같음 (CNN 97.2 → 97.6%): 모델은 시간 순서보다 프레임별 자세로 판단.
- 친구 테스트에서 틀린 스쿼트 창은 모두 무릎을 140° 아래로 굽히지 않은 '서 있는 창' (E0 8개, E3 6개, E4 1개).
- 남은 병목은 학습 인물 수 (처음 보는 사람 P3 69.8%).
