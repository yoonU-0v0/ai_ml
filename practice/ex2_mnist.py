import torch
import torch.nn as nn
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
print("Train data X:", train_dataset.data.shape)
print("Train data Y:", train_dataset.targets.shape)
# original data
print(train_dataset.data[0].shape)
print(train_dataset.targets[0].shape)

# preprocessing with image data
X_train = train_dataset.data.float()
X_train /= 255.0

X_test = test_dataset.data.float()
X_test /= 255.0

# Automatic Preprocessing for Image with Pytorch Library
image, label = train_dataset[0]
print("Image shape:", image.shape)
print("Label:", label)

# preprocessing with Label data
import torch.nn.functional as F
y_train = train_dataset.targets
y_train_onehot = F.one_hot(y_train, num_classes=10)
print(y_train_onehot.shape)

# # 4. Visualize
# plt.imshow(image.squeeze(), cmap="gray")
# plt.title(f"Label: {label}")
# plt.show()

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
# nn.Linear(28 * 28, 128) + nn.Tanh() : Perceptron layer
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 512),
    nn.Tanh(),
    nn.Linear(512,256),
    nn.Tanh(),
    nn.Linear(256,10),
    nn.Softmax(dim=1)
)
# print(model)
print(sum(p.numel() for p in model[0].parameters()))
print(sum(p.numel() for p in model[1].parameters()))
print(sum(p.numel() for p in model[2].parameters()))

# 1. Loss Function & Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters())

# 2. Get Data
image, label = train_dataset[0]

# 3. Forward Propagation
outputs = model(image.unsqueeze(0))

# 4. Compute Loss
loss = criterion(outputs, torch.tensor([label]))

# 5. Backpropagation
optimizer.zero_grad()
loss.backward()

# 6. Update Parameters
optimizer.step()


#todo assignment

model_student = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 256),
    nn.ReLU(),                # 슬라이드 58: ReLU는 기울기 소실 문제에 강해요
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
    nn.Softmax(dim=1)
)
print(model_student)