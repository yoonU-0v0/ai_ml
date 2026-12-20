"""p15_predict.py — 최종 모델(checkpoints/final_cnn.pth)로 키포인트 파일(.npz) 하나를 예측한다.
실행: python scripts/p15_predict.py data/test_keypoints/squat/squat_test_01_front.npz"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p6_experiments as E
from p2_create_dataset import load_raw_keypoints

def main(path):
    ck = torch.load(E.RESULTS_DIR.parent / "checkpoints" / "final_cnn.pth", map_location="cpu")
    model = E.ActionCNN(num_classes=3); model.load_state_dict(ck["state_dict"]); model.eval()
    X = E.windows(load_raw_keypoints(path).astype(np.float32))
    with torch.no_grad(): prob = torch.softmax(model(torch.from_numpy(X)), 1).numpy()
    for k, p in enumerate(prob):
        print(f"window {k:2d} (frames {k*E.STRIDE:4d}-{k*E.STRIDE+E.SEQ_LENGTH-1:4d}): {E.CLASSES[p.argmax()]:13s} " +
              "  ".join(f"{c} {x:.2f}" for c, x in zip(E.CLASSES, p)))
    m = prob.mean(0)
    print(f"\n영상 예측: {E.CLASSES[m.argmax()]}  (" + ", ".join(f"{c} {x:.2f}" for c, x in zip(E.CLASSES, m)) + ")")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else E.RAW_TEST_DIR / "squat" / "squat_test_02_45.npz")
