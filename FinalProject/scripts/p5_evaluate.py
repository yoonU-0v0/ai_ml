"""
p5_evaluate.py  —  학습에 쓰지 않은 테스트 영상 전체를 한 번에 평가

  · 영상 단위 예측 : 30프레임 창들의 확률을 평균해서 영상 하나의 동작을 결정 (p4와 같은 방식)
  · 창 단위 예측   : 30프레임 창 하나하나의 예측도 따로 집계
  · 혼동 행렬, precision / recall / F1, 틀린 영상 목록을 results/ 에 저장

입력 : data/(clean_)test_keypoints/<class>/*.npz, checkpoints/best_mlp.pth, data/dataset/labels.json
출력 : results/confusion_matrix_video.png   영상 단위 혼동 행렬
       results/confusion_matrix_window.png  창 단위 혼동 행렬
       results/test_predictions.csv         영상별 예측과 클래스별 확률
       results/test_report.txt              정확도·classification report·틀린 영상

실행 : final_project 폴더에서  python scripts/p5_evaluate.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TEST_KEYPOINT_DIR, DATASET_DIR, MODEL_PATH, RESULTS_DIR, SEQ_LENGTH, STRIDE, USE_CLEAN
from p3_train_mlp import ActionMLP
from p2_create_dataset import load_raw_keypoints


def windows(motion):
    seqs = [motion[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99)
            for s in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE)]
    return np.asarray(seqs, dtype=np.float32)


def plot_cm(y_true, y_pred, names, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(names))))
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, cmap="Blues", colorbar=False)
    acc = np.trace(cm) / max(cm.sum(), 1)
    ax.set_title(f"{title}\naccuracy = {acc:.1%}  (n = {cm.sum()})", fontsize=11)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm, acc


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATASET_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    model = ActionMLP(num_classes=len(labels))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()

    print("Test data:", TEST_KEYPOINT_DIR, "(post-processed)" if USE_CLEAN else "(raw)")
    v_true, v_pred, w_true, w_pred, rows = [], [], [], [], []

    for class_name in names:
        for path in sorted((TEST_KEYPOINT_DIR / class_name).glob("*.npz")):
            motion = load_raw_keypoints(path)
            if motion.ndim != 3 or len(motion) < SEQ_LENGTH:
                print(f"  (skip) too short or no person: {class_name}/{path.name}")
                continue
            X = torch.from_numpy(windows(motion))
            with torch.no_grad():
                prob = torch.softmax(model(X), dim=1).numpy()
            t = labels[class_name]
            p = int(prob.mean(0).argmax())
            v_true.append(t); v_pred.append(p)
            w_true += [t] * len(prob); w_pred += prob.argmax(1).tolist()
            rows.append([class_name, path.name, names[p], len(prob)] + prob.mean(0).round(4).tolist())
            mark = "O" if p == t else "X"
            print(f"  [{mark}] {class_name}/{path.name} → {names[p]} ({prob.mean(0)[p]:.2f})")

    if not v_true:
        print("테스트 영상이 없습니다. data/test_videos/<class>/ 에 영상을 넣고 p1(+p1_3)을 먼저 실행하세요.")
        return

    _, v_acc = plot_cm(v_true, v_pred, names, "Test videos (video-level)",
                       RESULTS_DIR / "confusion_matrix_video.png")
    _, w_acc = plot_cm(w_true, w_pred, names, "Test windows (30-frame clips)",
                       RESULTS_DIR / "confusion_matrix_window.png")

    with open(RESULTS_DIR / "test_predictions.csv", "w", encoding="utf-8") as f:
        f.write("true,file,predicted,n_windows," + ",".join(f"p_{n}" for n in names) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")

    wrong = [f"{r[0]}/{r[1]} → {r[2]}" for r in rows if r[0] != r[2]]
    report = (
        f"Test data: {'post-processed' if USE_CLEAN else 'raw'} keypoints\n"
        f"Video-level accuracy : {v_acc:.1%} ({sum(int(a == b) for a, b in zip(v_true, v_pred))}/{len(v_true)})\n"
        f"Window-level accuracy: {w_acc:.1%} ({sum(int(a == b) for a, b in zip(w_true, w_pred))}/{len(w_true)})\n\n"
        "Window-level classification report\n"
        + classification_report(w_true, w_pred, labels=list(range(len(names))), target_names=names, zero_division=0)
        + "\nWrong videos\n" + ("\n".join(wrong) if wrong else "(none)") + "\n"
    )
    (RESULTS_DIR / "test_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved → {RESULTS_DIR}")


if __name__ == "__main__":
    main()
