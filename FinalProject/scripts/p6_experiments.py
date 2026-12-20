"""
p6_experiments.py  —  보고서의 실험 표를 만드는 스크립트 (실험마다 하나만 바꿔서 비교)

  E0 베이스라인 MLP (학습 영상 9개, 원본 키포인트)
  E1 후처리(보간 + Savitzky-Golay 스무딩 + 발 바닥 맞추기) 키포인트로 학습
  E2 좌우 반전 증강 → 검증 누수로 기각
  E3 1D-CNN (서술형 평가 시점의 최종 모델)
  E4 [평가 이후 변경 사항] 추가 촬영 9개(새 장소에서 새 인물 P2 6개 + 새 인물 P3 3개)를 더한 18개로 1D-CNN 학습

평가: 검증 = 각도 하나 빼고 학습 → 빠진 각도로 검증 (3-fold, 영상 단위)
      테스트 = 학습에 한 번도 안 쓴 친구 영상 6개 / 시드 5개 평균 ± 표준편차
출력: results/experiments/summary.csv, <실험>_confusion_matrix.png, <실험>_test_videos.csv
실행: python scripts/p6_experiments.py [실험이름 ...]
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (RAW_TRAIN_DIR, RAW_TEST_DIR, CLEAN_TRAIN_DIR, CLEAN_TEST_DIR,
                    RESULTS_DIR, SEQ_LENGTH, STRIDE)
from p2_create_dataset import load_raw_keypoints
from p3_train_mlp import ActionMLP

OUT = RESULTS_DIR / "experiments"
CLASSES = ["jumping_jack", "lunge", "squat"]
VIEWS = ["front", "left45", "right45"]
SEEDS = [0, 1, 2, 3, 4]
EPOCHS, LR, BATCH = 30, 1e-3, 16

EXTRA_TRAIN_DIR = RAW_TRAIN_DIR.parent / "raw_keypoints_extra"   # 평가 이후 추가 촬영 9개

EXPERIMENTS = [
    # name,              input,   model, mirror, extra videos
    ("E0_baseline_mlp",  "raw",   "mlp", False, False),
    ("E1_postproc",      "clean", "mlp", False, False),
    ("E2_mirror",        "raw",   "mlp", True,  False),
    ("E3_cnn",           "raw",   "cnn", False, False),
    ("E4_cnn_more_data", "raw",   "cnn", False, True),    # 평가 이후 변경 사항
    ("E4b_mlp_more_data","raw",   "mlp", False, True),    # 참고: 같은 데이터에서 MLP
]

PAIRS = [(1,4),(2,5),(3,6),(7,8),(9,10),(11,12),(13,14),(15,16),(17,18),(19,20),(21,22),(23,24),(25,26),(27,28),(29,30),(31,32)]
PERM = list(range(33))
for a, b in PAIRS: PERM[a], PERM[b] = b, a


def mirror_aug(vids):
    """좌우 반전: x를 뒤집고 왼쪽/오른쪽 관절 번호를 맞바꾼 복사본을 추가."""
    out = []
    for v in vids:
        m = v["X"].reshape(len(v["X"]), SEQ_LENGTH, 33, 3)[:, :, PERM].copy()
        m[..., 0] *= -1
        out.append({**v, "name": v["name"] + "_mirror", "X": m.reshape(len(m), SEQ_LENGTH, 99)})
    return vids + out


class ActionCNN(nn.Module):
    """시간축(30프레임)을 따라 움직이는 패턴을 보는 1D-CNN. 입력 (B, 30, 99)."""
    def __init__(self, num_classes=3, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(99, ch, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(ch, ch, kernel_size=5, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(ch, num_classes),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2))


def normalize(m):
    """골반 중심을 원점으로, 몸통 길이(어깨 중심~골반 중심)를 1로 맞춤 → 키·카메라 거리 차이 제거."""
    pelvis = (m[:, 23] + m[:, 24]) / 2
    shoulder = (m[:, 11] + m[:, 12]) / 2
    torso = np.linalg.norm(shoulder - pelvis, axis=1).mean()
    return (m - pelvis[:, None, :]) / max(torso, 1e-6)


def windows(m):
    return np.asarray([m[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99)
                       for s in range(0, len(m) - SEQ_LENGTH + 1, STRIDE)], dtype=np.float32)


def load_videos(root, norm):
    vids = []
    for ci, c in enumerate(CLASSES):
        for p in sorted((root / c).glob("*.npz")):
            m = load_raw_keypoints(p).astype(np.float32)
            if norm:
                m = normalize(m)
            view = next((v for v in VIEWS if v in p.stem), "45")
            vids.append({"cls": ci, "name": p.stem, "view": view, "X": windows(m)})
    return vids


def train(vids, model_type, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    X = torch.from_numpy(np.concatenate([v["X"] for v in vids]))
    y = torch.tensor(sum([[v["cls"]] * len(v["X"]) for v in vids], []))
    model = ActionMLP(num_classes=3) if model_type == "mlp" else ActionCNN(num_classes=3)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossf = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(X), generator=g)
        for b in range(0, len(X), BATCH):
            i = perm[b:b + BATCH]
            opt.zero_grad(); lossf(model(X[i]), y[i]).backward(); opt.step()
    model.eval()
    with torch.no_grad():
        tr_acc = (model(X).argmax(1) == y).float().mean().item()
    return model, tr_acc


def evaluate(model, vids):
    out = []
    with torch.no_grad():
        for v in vids:
            pr = torch.softmax(model(torch.from_numpy(v["X"])), 1).numpy()
            out.append({**v, "prob": pr, "pred": int(pr.mean(0).argmax())})
    w_true = np.concatenate([[o["cls"]] * len(o["prob"]) for o in out])
    w_pred = np.concatenate([o["prob"].argmax(1) for o in out])
    v_acc = np.mean([o["pred"] == o["cls"] for o in out])
    return out, float(v_acc), float((w_true == w_pred).mean()), w_true, w_pred


def run(name, inp, model_type, use_mirror, extra):
    norm, views = False, VIEWS
    tr_root, te_root = (RAW_TRAIN_DIR, RAW_TEST_DIR) if inp == "raw" else (CLEAN_TRAIN_DIR, CLEAN_TEST_DIR)
    train_v = load_videos(tr_root, norm) + (load_videos(EXTRA_TRAIN_DIR, norm) if extra else [])
    test_v = load_videos(te_root, norm)
    aug = mirror_aug if use_mirror else (lambda v: v)

    # 1) leave-one-view-out validation (only when 2+ views are used)
    val_w, per_view = [], {h: [] for h in views}
    for seed in SEEDS:
        for hold in views:
            m, _ = train(aug([v for v in train_v if v["view"] != hold]), model_type, seed)
            _, _, w, _, _ = evaluate(m, [v for v in train_v if v["view"] == hold])
            val_w.append(w); per_view[hold].append(w)

    # 2) train on all training videos → test on unseen person
    tr, te_v, te_w, probs = [], [], [], []
    all_true, all_pred = [], []
    for seed in SEEDS:
        m, tr_acc = train(aug(train_v), model_type, seed)
        out, v_acc, w_acc, wt, wp = evaluate(m, test_v)
        tr.append(tr_acc); te_v.append(v_acc); te_w.append(w_acc)
        all_true.append(wt); all_pred.append(wp)
        probs.append(np.stack([o["prob"].mean(0) for o in out]))
    probs = np.mean(probs, 0)

    cm = confusion_matrix(np.concatenate(all_true), np.concatenate(all_pred), labels=[0, 1, 2])
    cm_seed = np.round(cm / len(SEEDS)).astype(int)   # 시드 1회당 평균 개수
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay(cm_seed, display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name} · test windows\naccuracy = {np.mean(te_w):.1%} (mean of {len(SEEDS)} seeds)", fontsize=10)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.tight_layout(); fig.savefig(OUT / f"{name}_confusion_matrix.png", dpi=150); plt.close(fig)

    with open(OUT / f"{name}_test_videos.csv", "w", encoding="utf-8") as f:
        f.write("video,true,predicted," + ",".join(f"p_{c}" for c in CLASSES) + "\n")
        for v, p in zip(test_v, probs):
            f.write(f"{v['name']},{CLASSES[v['cls']]},{CLASSES[int(p.argmax())]}," + ",".join(f"{x:.3f}" for x in p) + "\n")

    n_train_w = sum(len(v["X"]) for v in train_v)
    row = dict(name=name, input=inp, model=model_type, mirror=use_mirror, extra=extra,
               train_videos=len(train_v), train_windows=n_train_w,
               train_acc=np.mean(tr),
               val_acc=np.mean(val_w), val_std=np.std(val_w),
               val_front=np.mean(per_view["front"]), val_left45=np.mean(per_view["left45"]), val_right45=np.mean(per_view["right45"]),
               test_video_acc=np.mean(te_v), test_window_acc=np.mean(te_w), test_window_std=np.std(te_w))
    print(f"{name:18s} train {row['train_acc']:.1%} | val {row['val_acc']:.1%} ± {row['val_std']:.1%} "
          f"(front {row['val_front']:.1%} / left45 {row['val_left45']:.1%} / right45 {row['val_right45']:.1%}) | "
          f"test video {row['test_video_acc']:.1%} | test window {row['test_window_acc']:.1%} ± {row['test_window_std']:.1%}")
    for v, p in zip(test_v, probs):
        print(f"      {'O' if p.argmax() == v['cls'] else 'X'} {v['name']:28s} " +
              "  ".join(f"{c[:5]} {x:.2f}" for c, x in zip(CLASSES, p)))
    print("      cm (per seed):", cm_seed.tolist())
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1:]
    rows = [run(*e) for e in EXPERIMENTS if not only or e[0] in only]
    keys = list(rows[0].keys())
    path = OUT / ("summary.csv" if not only else "summary_partial.csv")
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.4f}" if isinstance(r[k], (float, np.floating)) else str(r[k]) for k in keys) + "\n")
    print("Saved →", path)


if __name__ == "__main__":
    main()
