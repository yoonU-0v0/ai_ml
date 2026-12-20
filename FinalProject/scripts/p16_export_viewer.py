"""p16_export_viewer.py — 결과 탐색 웹페이지(viewer/index.html)에 넣을 데이터를 만든다 → viewer/data.js
 · 영상: 테스트 6개(친구) + 추가 영상 9개(P2·P3)
 · 모델: E0 베이스라인 MLP, E3 1D-CNN (둘 다 학습 9개), E4 최종 CNN (학습 18개) — 시드 0
 · 영상마다: 3D 키포인트(프레임 × 33 × xyz), 창별 확률, 프레임별 좌우 무릎 각도"""
import sys, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p6_experiments as E
from p2_create_dataset import load_raw_keypoints
from p8_knee_angle import knees

ROOT = E.RESULTS_DIR.parent
JOINTS = [0] + list(range(11, 33))   # 코 + 어깨~발 (얼굴 세부 점 제외)

def meta(name, group):
    view = "정면" if "front" in name else ("왼45°" if "left45" in name else ("오45°" if "right45" in name else "45°"))
    person = "친구" if group == "test" else ("P2" if name.endswith("P2") else "P3")
    return view, person

def main():
    old = E.load_videos(E.RAW_TRAIN_DIR, False); ext = E.load_videos(E.EXTRA_TRAIN_DIR, False)
    models = {"E0": E.train(old, "mlp", 0)[0], "E3": E.train(old, "cnn", 0)[0], "E4": E.train(old + ext, "cnn", 0)[0]}
    videos = []
    for group, root in [("test", E.RAW_TEST_DIR), ("extra", E.EXTRA_TRAIN_DIR)]:
        for ci, c in enumerate(E.CLASSES):
            for p in sorted((root / c).glob("*.npz")):
                m = load_raw_keypoints(p).astype(np.float32)
                X = torch.from_numpy(E.windows(m))
                probs = {}
                for k, mod in models.items():
                    if group == "extra" and k == "E4":
                        continue                      # E4는 이 영상으로 학습했으므로 평가하지 않음
                    with torch.no_grad():
                        probs[k] = np.round(torch.softmax(mod(X), 1).numpy(), 3).tolist()
                L, R = knees(m)
                view, person = meta(p.stem, group)
                videos.append({"name": p.stem, "group": group, "cls": c, "view": view, "person": person,
                               "kp": np.round(m[:, JOINTS] * 100).astype(int).reshape(len(m), -1).tolist(),   # cm, 관절 23개
                               "knee": [np.round(L).astype(int).tolist(), np.round(R).astype(int).tolist()], "probs": probs})
    out = ROOT / "viewer"; out.mkdir(exist_ok=True)
    data = {"joints": JOINTS, "classes": E.CLASSES, "seq": E.SEQ_LENGTH, "stride": E.STRIDE, "videos": videos}
    (out / "data.js").write_text("window.DATA = " + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n", encoding="utf-8")
    for k in models:
        t = [(v["cls"], E.CLASSES[int(np.argmax(w))]) for v in videos if v["group"] == "test" and k in v["probs"] for w in v["probs"][k]]
        print(k, "test window acc", np.mean([a == b for a, b in t]).round(4), "wrong", sum(a != b for a, b in t))
    print("size MB", (out / "data.js").stat().st_size / 1e6)

if __name__ == "__main__":
    main()
