"""p9_shuffle.py — 프레임 순서를 섞으면 결과가 어떻게 바뀌는가? (서술형 3번 예측 검증)
학습은 그대로(원래 순서) 하고, 테스트 창 안의 30프레임 순서만 무작위로 섞어서 / 뒤집어서 평가한다."""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p6_experiments as E

def acc(model, vids, f):
    t, p = [], []
    with torch.no_grad():
        for v in vids:
            X = torch.from_numpy(f(v["X"]))
            p += model(X).argmax(1).tolist(); t += [v["cls"]] * len(X)
    return float(np.mean(np.array(t) == np.array(p)))

def main():
    tv = E.load_videos(E.RAW_TRAIN_DIR, False); te = E.load_videos(E.RAW_TEST_DIR, False)
    rng = np.random.default_rng(0)
    def shuffle(X): return np.stack([x[rng.permutation(30)] for x in X])
    def reverse(X): return X[:, ::-1].copy()
    rows = []
    for mt in ["mlp", "cnn"]:
        r = {"orig": [], "shuffle": [], "reverse": []}
        for seed in E.SEEDS:
            m, _ = E.train(tv, mt, seed)
            r["orig"].append(acc(m, te, lambda X: X))
            r["shuffle"].append(np.mean([acc(m, te, shuffle) for _ in range(5)]))
            r["reverse"].append(acc(m, te, reverse))
        line = f"{mt.upper()}: " + " | ".join(f"{k} {np.mean(v):.1%} ± {np.std(v):.1%}" for k, v in r.items())
        print(line); rows.append(line)
    (E.RESULTS_DIR / "analysis").mkdir(parents=True, exist_ok=True)
    (E.RESULTS_DIR / "analysis" / "frame_shuffle.txt").write_text("\n".join(rows) + "\n")

if __name__ == "__main__":
    main()
