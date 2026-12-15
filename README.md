# DermaMNIST Skin Lesion Classification: ResNet18 vs ViT-Tiny

7-class skin lesion classification on DermaMNIST (MedMNIST v2, 64×64 RGB; 7,007 train / 1,003 val / 2,005 test), comparing a CNN trained from scratch with an ImageNet-pretrained Vision Transformer, plus a controlled baseline (pretrained ResNet18 trained with the ViT's exact recipe) and Grad-CAM / attention-map visualizations.

## Setup of the models

The original two pipelines differ in more than the architecture, so a third run isolates the architecture.

| | ResNet18 (scratch) | ResNet18 (pretrained, same recipe) | ViT-Tiny (`vit_tiny_patch16_224`, timm) |
|---|---|---|---|
| Initialization | Random | ImageNet-pretrained (torchvision) | ImageNet-pretrained |
| Input size | 64×64 | Upsampled to 224×224 | Upsampled to 224×224 |
| Augmentation | None (normalize only) | RandomResizedCrop, flips, ColorJitter, Mixup | RandomResizedCrop, flips, ColorJitter, Mixup |
| Loss | Cross-entropy | Label-smoothing cross-entropy (0.1) | Label-smoothing cross-entropy (0.1) |
| Optimizer / schedule | SGD (lr 1e-3, momentum 0.9), cosine, 100 epochs | AdamW (lr 3e-4, wd 0.05), 5-epoch warmup + cosine, up to 200 epochs, early stopping (patience 25) | same as left |
| Code | `ResNet18.ipynb` | `resnet18_pretrained_224.py` | `Vit_tiny_patch16_224.ipynb` |

## Results (test set, weighted average)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| ResNet18 (scratch, 64px) | 72.57% | 68.34% | 72.57% | 69.94% |
| ResNet18 (pretrained, 224px, ViT recipe) | 85.64% | 85.11% | 85.64% | 85.18% |
| ViT-Tiny (pretrained, 224px) | **85.79%** | **85.66%** | **85.79%** | **85.64%** |

- ResNet18 from scratch collapses toward the majority class (class 5 recall 92.2%; classes 0 and 4 around 20%).
- Pretrained ResNet18 with the ViT recipe: macro-F1 75.8%, balanced accuracy 73.2%, macro one-vs-rest AUC 0.965. Minority classes improve but remain the weak spot (class 0 recall 59%, class 4 58%; class 5 95%). Best validation accuracy 86.2% at epoch 60; early stopping at epoch 85. Full metrics, confusion matrix and training curve: `results/resnet18_pretrained_224.json`.
- ViT-Tiny is much more balanced than the scratch CNN; per-class AUC 0.93–1.00.

## What the comparison shows

Given the same pretraining, input size, augmentation, loss and schedule, ResNet18 reaches 85.6% test accuracy against ViT-Tiny's 85.8%. The 13-point gap between the original two runs therefore came from **pretraining, resolution and the training recipe**, not from CNN vs Transformer. Each configuration was trained once (single seed), so a 0.15-point difference is within run-to-run noise.

## Run

```bash
pip install -r Requirements.txt
# or: pip install torch torchvision timm medmnist numpy matplotlib seaborn scikit-learn grad-cam
```

- `ResNet18.ipynb` — expects `dermamnist_64.npz` in the repository root (download from MedMNIST)
- `Vit_tiny_patch16_224.ipynb` — downloads the dataset automatically through the `medmnist` API
- `resnet18_pretrained_224.py` — the controlled baseline: `python resnet18_pretrained_224.py --workers 0` (needs `torch`, `torchvision`, `medmnist`, `scikit-learn`; about 37–80 s per epoch on an RTX 3060 Laptop GPU with `--workers 0`; on Windows, more workers can fail with error 1455 if the page file is small)

Trained weights are not included; the notebooks save the best checkpoint when run. PDF exports of both notebooks and the project report are included.

## Next steps

1. Repeat each configuration over several seeds and report mean ± std
2. Class-weighted loss or resampling for minority classes (classes 0 and 4)
3. Report macro-F1 and balanced accuracy for the two notebook runs as well
