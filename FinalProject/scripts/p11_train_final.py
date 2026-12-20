"""p11_train_final.py — 최종 모델(E4: 1D-CNN, 학습 영상 18개)을 학습해 checkpoints/final_cnn.pth로 저장하고 테스트 영상으로 평가."""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p6_experiments as E

def main(seed=0):
    tv = E.load_videos(E.RAW_TRAIN_DIR, False) + E.load_videos(E.EXTRA_TRAIN_DIR, False)
    te = E.load_videos(E.RAW_TEST_DIR, False)
    model, tr = E.train(tv, "cnn", seed)
    out, v_acc, w_acc, _, _ = E.evaluate(model, te)
    ck = E.RESULTS_DIR.parent / "checkpoints"; ck.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": E.CLASSES, "seq_len": E.SEQ_LENGTH}, ck / "final_cnn.pth")
    print(f"train {tr:.1%} | test video {v_acc:.0%} | test window {w_acc:.1%}")
    for o in out:
        wrong = np.where(o["prob"].argmax(1) != o["cls"])[0]
        print(f"  {o['name']:28s} -> {E.CLASSES[o['pred']]:13s} wrong windows {wrong.tolist()}")

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
