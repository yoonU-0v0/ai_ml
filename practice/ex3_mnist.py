import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


# 1. Transform
transform = transforms.ToTensor()
# 2. Download MNIST
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)
test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# 3. Check data
print("Train data:", train_dataset.data.shape)
print("Test data:", test_dataset.data.shape)

image, label = train_dataset[0]

print("Image shape:", image.shape)
print("Label:", label)

# 4. Visualize
plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Label: {label}")
plt.show()

# 5. Dataloader (for Training Process)
from torch.utils.data import DataLoader

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)
test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)
# Batch-based data processing
images, labels = next(iter(train_loader))
print("Images:", images.shape)
print("Labels:", labels.shape)

# 6. Construct the MLP
# nn.Linear(28 * 28, 128) -> nn.ReLU() : perceptron
import torch.nn as nn
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)
print(model)

model_student = nn.Sequential(
    nn.Flatten(),             # 28x28 사진을 784칸 한 줄로 펴기
    nn.Linear(28 * 28, 512),  # 784 → 512
    nn.ReLU(),
    nn.Linear(512, 256),      # 512 → 256
    nn.ReLU(),
    nn.Linear(256, 10),       # 256 → 10 (숫자 0~9)
    nn.Softmax(dim=1)         # 확률로 바꾸기
)
print(model_student)