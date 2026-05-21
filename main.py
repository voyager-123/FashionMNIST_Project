from __future__ import annotations

import time
from typing import List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


class FashionCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def get_dataloaders(batch_size: int) -> Tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    train_ds = datasets.FashionMNIST(root="data", train=True, download=False, transform=transform)
    test_ds = datasets.FashionMNIST(root="data", train=False, download=False, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    acc = correct / total
    return avg_loss, acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    acc = correct / total
    return avg_loss, acc


def plot_curves(train_losses: List[float], test_losses: List[float]) -> None:
    epochs = list(range(1, len(train_losses) + 1))
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, train_losses, label="train loss")
    plt.plot(epochs, test_losses, label="test loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("FashionMNIST Loss Curves")
    plt.legend()
    plt.tight_layout()
    plt.show()


@torch.no_grad()
def show_samples(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_images: int = 8,
) -> None:
    class_names = [
        "T-shirt/top",
        "Trouser",
        "Pullover",
        "Dress",
        "Coat",
        "Sandal",
        "Shirt",
        "Sneaker",
        "Bag",
        "Ankle boot",
    ]

    model.eval()
    images, labels = next(iter(loader))
    images = images.to(device)
    labels = labels.to(device)
    outputs = model(images)
    preds = torch.argmax(outputs, dim=1)

    count = min(max_images, images.size(0))
    plt.figure(figsize=(12, 3))
    for i in range(count):
        plt.subplot(1, count, i + 1)
        plt.imshow(images[i].cpu().squeeze(0), cmap="gray")
        true_name = class_names[labels[i].item()]
        pred_name = class_names[preds[i].item()]
        plt.title(f"T:{true_name}\nP:{pred_name}", fontsize=8)
        plt.axis("off")
    plt.tight_layout()
    plt.show()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    batch_size = 128
    epochs = 5
    lr = 1e-3

    train_loader, test_loader = get_dataloaders(batch_size)
    model = FashionCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_losses: List[float] = []
    test_losses: List[float] = []

    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        elapsed = time.time() - start
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"test loss {test_loss:.4f} acc {test_acc:.4f} | "
            f"{elapsed:.1f}s"
        )

    torch.save(model.state_dict(), "fashion_mnist_cnn.pt")
    print("Saved model to fashion_mnist_cnn.pt")
    plot_curves(train_losses, test_losses)
    show_samples(model, test_loader, device)


if __name__ == "__main__":
    main()
