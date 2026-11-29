# 3D Motion Data Post-Processing

인공지능과머신러닝 01분반 · 윤형주 · Assignment: 3D Motion Data Post-Processing

스쿼트 영상에서 MediaPipe로 3D 관절 좌표를 추출하고, 교수님이 제공하신 후처리(p1_2)와 직접 구현한 추가 후처리(p1_3)를 적용한 뒤 결과를 비교합니다(p1_4).

## Pipeline

| Step | File | 내용 |
|---|---|---|
| 1 | `scripts/p1_create_raw_keypoints.py` | 영상 → MediaPipe Pose (model_complexity=2) 3D world landmarks, 33 joints × (x, y, z) → `.npz` (교수님 코드, 입력 폴더 구조만 수정) |
| 2 | `scripts/p1_2_post_processing.py` | 교수님 제공 후처리: 프레임마다 가장 낮은 발끝을 바닥(y = 0)으로 맞춤, y < 0 clamp, Unity용 CSV 출력 (수정 없음) |
| 3 | `scripts/p1_3_extra_post_processing.py` | **Bonus** 추가 후처리: ① 누락 프레임 선형 보간 ② Savitzky-Golay smoothing (window 9, order 2) ③ 뒤꿈치 포함 grounding |
| 4 | `scripts/p1_4_compare.py` | **Bonus** 시각화: 골반·발 높이 그래프, jitter 비교 그래프, Raw / p1_2 / p1_3 3D 스켈레톤 나란히 재생 영상 |

## How to run

`final_project` 폴더(이 저장소의 `scripts` 상위 폴더)에서 실행합니다. 환경: `ai_ml_final` (python 3.10, mediapipe 0.10.21).

```bash
# 1) data/raw_videos/squat/squat.mov 에 영상을 넣고
python scripts/p1_create_raw_keypoints.py
# 2) data/raw_keypoints/squat/squat.npz 를 data/raw_keypoints/ 바로 아래로 옮긴 뒤
python scripts/p1_2_post_processing.py
python scripts/p1_3_extra_post_processing.py
python scripts/p1_4_compare.py
```

## Results (squat, side view, 41.5 s, 1,250 frames @ 30 fps)

| | Raw | Provided p1_2 | p1_3 (ours) |
|---|---|---|---|
| 기준 | 골반 = 원점 | 발 = 바닥 | 발 = 바닥 |
| 골반 높이 | 항상 ≈ 0 m | 0.50 ~ 0.86 m | 0.50 ~ 0.86 m |
| Jitter (mm/frame²) | 16.4 | 18.2 (+11%) | 6.0 (−63%) |

- 검출: 1,250 / 1,250 프레임 (누락 0)
- 측면 촬영으로 가려진 왼쪽 무릎 visibility 평균 0.19 (오른쪽 0.98), 왼쪽 허벅지 길이 SD 4.2 cm (오른쪽 1.2 cm). Smoothing으로는 해결되지 않는 한계.

`results/` 폴더: 비교 그래프(png), 3D 비교 영상(mp4), 추출된 키포인트(npz), Unity용 CSV.
