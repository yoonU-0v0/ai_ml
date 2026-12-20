"""p12_image_landmarks.py — 데모 영상에 뼈대를 그리기 위한 2D 이미지 좌표(0~1) 추출. 출력: data/demo_landmarks/<영상>.npy (프레임, 33, 3[x, y, visibility])"""
import sys, os
import numpy as np, cv2, mediapipe as mp
def run(path, out):
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True)
    cap = cv2.VideoCapture(path); rows = []
    while True:
        ok, f = cap.read()
        if not ok: break
        r = pose.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        rows.append([[l.x, l.y, l.visibility] for l in r.pose_landmarks.landmark] if r.pose_landmarks else np.full((33, 3), np.nan))
    pose.close(); np.save(out, np.asarray(rows, np.float32)); print("done", out, flush=True)
if __name__ == "__main__":
    os.makedirs(sys.argv[1], exist_ok=True)
    for p in sys.argv[2:]: run(p, os.path.join(sys.argv[1], os.path.basename(p)[:-4] + ".npy"))
