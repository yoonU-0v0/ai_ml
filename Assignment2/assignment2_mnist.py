"""
[Assignment 2] MNIST Classification
- Task 1 (필수): 내가 설계한 모델(MLP 개선판, CNN)과 수업 원본 MLP 성능 비교
- Task 2 (선택): 내가 직접 쓴 손글씨 숫자 이미지 분류 + 시각화

실행:  python assignment2_mnist.py
결과:  results.png (Loss/정확도 그래프), results.txt (표), best_cnn.pth (학습된 CNN)
       my_digit_result.png (손글씨 이미지를 넣었을 때)
"""
import time
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# ============================================================
# 0. 설정 (여기만 바꾸면 돼요)
# ============================================================
EPOCHS = 5            # 모든 모델을 같은 조건으로 5 epoch 학습
BATCH_SIZE = 64       # 수업 코드와 동일
LR = 1e-3             # Adam 기본 학습률 (수업 코드와 동일)
MY_DIGIT_PATH = None  # Task 2: 내 손글씨 이미지 경로. 예) "my_digit.png"  (없으면 None)

torch.manual_seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ============================================================
# 1. 데이터 (수업 코드와 동일: ToTensor -> 0~1 값)
# ============================================================
transform = transforms.ToTensor()
train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ============================================================
# 2. 모델 3개
# ============================================================
# (A) 수업 원본 MLP (ex2_mnist.py 그대로) - 비교 기준(baseline)
def build_baseline_mlp():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 512),
        nn.Tanh(),
        nn.Linear(512, 256),
        nn.Tanh(),
        nn.Linear(256, 10),
        nn.Softmax(dim=1),
    )


# (B) 개선한 MLP: Tanh -> ReLU, BatchNorm, Dropout 추가, 마지막 Softmax 제거
#     (CrossEntropyLoss 안에 이미 Softmax가 들어 있어서 두 번 할 필요가 없음)
def build_improved_mlp():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(512, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, 10),
    )


# (C) CNN + MLP: Conv 블록 2개로 이미지 특징을 뽑고, MLP(Linear)로 분류
def build_cnn():
    return nn.Sequential(
        # Conv 블록 1: 1x28x28 -> 32x14x14
        nn.Conv2d(1, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),
        # Conv 블록 2: 32x14x14 -> 64x7x7
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),
        # MLP 분류기
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 10),
    )


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ============================================================
# 3. 학습 / 평가 함수
# ============================================================
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total


def train(model, name):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    history = {"train_loss": [], "train_acc": [], "test_acc": []}

    print(f"\n===== {name}  (파라미터 수: {count_params(model):,}) =====")
    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)              # 1) Forward
            loss = criterion(outputs, labels)    # 2) Loss
            optimizer.zero_grad()
            loss.backward()                      # 3) Backpropagation
            optimizer.step()                     # 4) Update

            running_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total
        test_acc = evaluate(model, test_loader)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)
        print(f"Epoch {epoch}/{EPOCHS} | loss {train_loss:.4f} | "
              f"train acc {train_acc:.2f}% | test acc {test_acc:.2f}%")
    history["time"] = time.time() - start
    history["params"] = count_params(model)
    return model, history


# ============================================================
# 4. Task 1: 세 모델 학습 & 비교
# ============================================================
experiments = [
    ("Baseline MLP (class)", build_baseline_mlp()),
    ("Improved MLP", build_improved_mlp()),
    ("CNN + MLP (mine)", build_cnn()),
]
results = {}
trained = {}
for name, model in experiments:
    trained[name], results[name] = train(model, name)

# 결과 표
lines = [f"{'Model':<22}{'Params':>10}{'Final loss':>12}{'Train acc':>11}{'Test acc':>10}{'Time(s)':>9}"]
for name, h in results.items():
    lines.append(f"{name:<22}{h['params']:>10,}{h['train_loss'][-1]:>12.4f}"
                 f"{h['train_acc'][-1]:>10.2f}%{h['test_acc'][-1]:>9.2f}%{h['time']:>9.0f}")
table = "\n".join(lines)
print("\n" + table)
with open("results.txt", "w", encoding="utf-8") as f:
    f.write(table + "\n")

# 그래프 (Loss / Test 정확도)
epochs = range(1, EPOCHS + 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for name, h in results.items():
    axes[0].plot(epochs, h["train_loss"], marker="o", label=name)
    axes[1].plot(epochs, h["test_acc"], marker="o", label=name)
axes[0].set_title("Training Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross-entropy loss")
axes[1].set_title("Test Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")
for ax in axes:
    ax.set_xticks(list(epochs))
    ax.grid(alpha=0.3)
    ax.legend()
plt.tight_layout()
plt.savefig("results.png", dpi=150)
print("그래프 저장: results.png")

best_model = trained["CNN + MLP (mine)"]
torch.save(best_model.state_dict(), "best_cnn.pth")
print("모델 저장: best_cnn.pth")


# ============================================================
# 5. Task 2 (선택): 내 손글씨 숫자 분류
# ============================================================
def predict_my_digit(image_path, model):
    """
    흰 종이에 검은 펜으로 쓴 숫자 사진/그림을 MNIST 형식으로 바꿔서 분류.
    MNIST는 '검은 배경 + 흰 글씨, 28x28, 숫자가 가운데'라서 그 형태로 맞춰 줌.
    """
    from PIL import Image, ImageOps
    import numpy as np

    img = Image.open(image_path).convert("L")          # 1) 흑백으로
    arr = np.array(img).astype(np.float32)
    if arr.mean() > 127:                                # 2) 배경이 밝으면 색 반전
        arr = 255.0 - arr
    arr[arr < 50] = 0                                   # 3) 옅은 그림자/잡음 제거

    ys, xs = np.nonzero(arr)                            # 4) 숫자 부분만 잘라내기
    if len(xs) > 0:
        arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    digit = Image.fromarray(arr.astype(np.uint8))

    digit.thumbnail((20, 20))                           # 5) 20x20 안에 맞추고
    canvas = Image.new("L", (28, 28), 0)                #    28x28 가운데에 붙이기 (MNIST 방식)
    canvas.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))

    x = transforms.ToTensor()(canvas).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu()
    pred = int(probs.argmax())

    # 6) 시각화: 원본 / 모델이 본 28x28 / 확률 막대
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("My image")
    axes[1].imshow(canvas, cmap="gray")
    axes[1].set_title("Preprocessed (28x28)")
    for ax in axes[:2]:
        ax.axis("off")
    axes[2].bar(range(10), probs.numpy())
    axes[2].set_xticks(range(10))
    axes[2].set_title(f"Prediction: {pred}  ({probs[pred] * 100:.1f}%)")
    plt.tight_layout()
    plt.savefig("my_digit_result.png", dpi=150)
    plt.show()
    print(f"예측 결과: {pred}  (확신도 {probs[pred] * 100:.1f}%)")
    return pred


if MY_DIGIT_PATH is not None and os.path.exists(MY_DIGIT_PATH):
    predict_my_digit(MY_DIGIT_PATH, best_model)
