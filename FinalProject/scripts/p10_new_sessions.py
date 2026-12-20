"""p10_new_sessions.py — [평가 이후 변경 사항] 추가 촬영 9개로 일반화 다시 확인
 (1) 원래 9개로 학습한 E0(MLP)·E3(CNN)을 새 영상 9개(새 인물 P2 6개 + 새 인물 P3 3개, 새 장소)에 테스트
 (2) 세션 빼고 검증: 18개 중 한 사람(P2 / P3)을 빼고 학습 → 빠진 세션으로 평가"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p6_experiments as E

OUT = E.RESULTS_DIR / "analysis"; OUT.mkdir(parents=True, exist_ok=True)

def ev(train, test, mt):
    acc, cms, per = [], [], {}
    for s in E.SEEDS:
        m, _ = E.train(train, mt, s)
        out, _, w, wt, wp = E.evaluate(m, test)
        acc.append(w); cms.append(E.confusion_matrix(wt, wp, labels=[0, 1, 2]))
        for o in out:
            per.setdefault(o["name"], []).append(np.bincount(o["prob"].argmax(1), minlength=3) / len(o["prob"]))
    return np.mean(acc), np.std(acc), np.round(np.mean(cms, 0)).astype(int), {k: np.mean(v, 0) for k, v in per.items()}

def main():
    old = E.load_videos(E.RAW_TRAIN_DIR, False); ext = E.load_videos(E.EXTRA_TRAIN_DIR, False)
    C = [v for v in ext if v["name"].endswith("_P2")]; P = [v for v in ext if v["name"].endswith("_P3")]
    lines, res = [], {}
    for label, mt, tr, te in [("E0 MLP: 9 -> new 9", "mlp", old, C + P), ("E3 CNN: 9 -> new 9", "cnn", old, C + P),
                              ("CNN: 9+P3 -> P2", "cnn", old + P, C), ("CNN: 9+P2 -> P3", "cnn", old + C, P)]:
        a, s, cm, per = ev(tr, te, mt); res[label] = (a, s, cm, per)
        lines.append(f"{label:22s} window acc {a:.1%} ± {s:.1%}   cm {cm.tolist()}")
        for k, v in per.items():
            lines.append(f"      {k:28s} " + "  ".join(f"{c[:5]} {x:.2f}" for c, x in zip(E.CLASSES, v)))
    txt = "\n".join(lines); print(txt); (OUT / "new_sessions.txt").write_text(txt + "\n")
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.8))
    for ax, k in zip(axs, ["E0 MLP: 9 -> new 9", "E3 CNN: 9 -> new 9"]):
        a, s, cm, _ = res[k]
        E.ConfusionMatrixDisplay(cm, display_labels=E.CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{k.split(':')[0]} on 9 new videos\nwindow acc {a:.1%}", fontsize=10)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.tight_layout(); fig.savefig(OUT / "new_videos_confusion.png", dpi=150)

if __name__ == "__main__":
    main()
