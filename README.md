# DermaMNIST Skin Lesion Classification: ResNet18 vs ViT-Tiny

7-class skin lesion classification on DermaMNIST (MedMNIST v2, 64×64 RGB; 7,007 train / 1,003 val / 2,005 test), comparing a CNN trained from scratch with an ImageNet-pretrained Vision Transformer, plus Grad-CAM and attention-map visualizations.

## Setup of the two models

The two pipelines differ in more than the architecture. Read the results with this in mind.

| | ResNet18 | ViT-Tiny (`vit_tiny_patch16_224`, timm) |
|---|---|---|
| Initialization | Random (from scratch) | ImageNet-pretrained |
| Input size | 64×64 | Upsampled to 224×224 |
| Augmentation | None (normalize only) | RandomResizedCrop, Mixup |
| Loss | Cross-entropy | Label-smoothing cross-entropy (0.1) |
| Optimizer / schedule | SGD (lr 1e-3, momentum 0.9), cosine, 100 epochs | AdamW (lr 3e-4), warmup + cosine, up to 200 epochs, early stopping |

## Results (test set, weighted average)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| ResNet18 (scratch, 64px) | 72.57% | 68.34% | 72.57% | 69.94% |
| ViT-Tiny (pretrained, 224px) | **85.79%** | **85.66%** | **85.79%** | **85.64%** |

- ResNet18 collapses toward the majority class (class 5 recall 92.2%; classes 0 and 4 around 20%).
- ViT-Tiny is much more balanced across classes; per-class AUC 0.93–1.00.

## What the comparison does and does not show

The 13-point gap reflects **pretraining + higher resolution + stronger regularization** together, not CNN vs Transformer alone. A fair architecture comparison would train an ImageNet-pretrained ResNet18 with the same input size, augmentation, loss and schedule. That run is listed under next steps.

## Run

```bash
pip install -r Requirements.txt
# or: pip install torch torchvision timm medmnist numpy matplotlib seaborn scikit-learn grad-cam
```

- `ResNet18.ipynb` — expects `dermamnist_64.npz` in the repository root (download from MedMNIST)
- `Vit_tiny_patch16_224.ipynb` — downloads the dataset automatically through the `medmnist` API

Trained weights are not included; the notebooks save the best checkpoint when run. PDF exports of both notebooks and the project report are included.

## Next steps

1. Pretrained ResNet18 at 224px with the same recipe as ViT-Tiny (fair baseline)
2. Class-weighted loss or resampling for minority classes
3. Report macro-F1 and balanced accuracy alongside weighted metrics
