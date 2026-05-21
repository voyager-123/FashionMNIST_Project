# FashionMNIST Project

Minimal PyTorch CNN training for FashionMNIST with loss curves and sample predictions.

## Setup

1) Create/activate the venv (already included in this repo).
2) Install dependencies:

powershell
.\Fashion.venv\Scripts\python -m pip install torch torchvision matplotlib

## Download dataset

powershell
.\Fashion.venv\Scripts\python -c "from torchvision import datasets; datasets.FashionMNIST(root='data', train=True, download=True); datasets.FashionMNIST(root='data', train=False, download=True); print('done')"

## Train

powershell
.\Fashion.venv\Scripts\python main.py

## Outputs

- Model checkpoint: `fashion_mnist_cnn.pt`
- Loss curve plot (train vs test)
- Sample prediction images (true label vs predicted label)
