"""Fair CNN baseline: ImageNet-pretrained ResNet18 trained with the ViT-Tiny recipe.

Everything except the backbone matches `Vit_tiny_patch16_224.ipynb`:
64x64 DermaMNIST images upsampled to 224x224, the same augmentation
(RandomResizedCrop(scale 0.8-1), horizontal/vertical flips, ColorJitter 0.2,
ImageNet normalization), label-smoothing cross-entropy (0.1), Mixup (alpha 0.2),
AdamW (lr 3e-4, weight decay 0.05), 5 warmup epochs + cosine schedule, batch 64,
gradient clipping 5.0, AMP, up to 200 epochs with early stopping (patience 25)
on validation accuracy. The best-validation checkpoint is evaluated on the test set.

Usage:
    python resnet18_pretrained_224.py --out runs/resnet18_pretrained_224
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from medmnist import DermaMNIST
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import LambdaLR
from torchvision import models, transforms

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, x, target):
        logprobs = torch.log_softmax(x, dim=-1)
        nll = -logprobs.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)
        smooth = -logprobs.mean(dim=-1)
        return ((1 - self.smoothing) * nll + self.smoothing * smooth).mean()


def mixup(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def cosine_with_warmup(optimizer, warmup_steps, total_steps, min_lr=1e-6):
    def f(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(min_lr, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, f)


def loaders(root, batch_size, workers):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    kw = dict(download=True, size=64, root=root)
    sets = {
        'train': DermaMNIST(split='train', transform=train_tf, **kw),
        'val': DermaMNIST(split='val', transform=eval_tf, **kw),
        'test': DermaMNIST(split='test', transform=eval_tf, **kw),
    }
    common = dict(batch_size=batch_size, num_workers=workers, pin_memory=True,
                  persistent_workers=workers > 0)
    return {
        'train': torch.utils.data.DataLoader(sets['train'], shuffle=True, drop_last=False, **common),
        'val': torch.utils.data.DataLoader(sets['val'], shuffle=False, **common),
        'test': torch.utils.data.DataLoader(sets['test'], shuffle=False, **common),
    }


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        with torch.autocast('cuda', enabled=device.type == 'cuda'):
            out = model(x.to(device, non_blocking=True))
        ps.append(out.float().softmax(-1).cpu())
        ys.append(y.squeeze(1).long())
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/resnet18_pretrained_224')
    ap.add_argument('--data', default=os.path.expanduser('~/.medmnist'))
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--patience', type=int, default=25)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.data, exist_ok=True)
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dl = loaders(args.data, args.batch_size, args.workers)
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 7)
    model.to(device)

    criterion = LabelSmoothingCrossEntropy(0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999),
                                  eps=1e-8, weight_decay=0.05)
    steps = len(dl['train'])
    scheduler = cosine_with_warmup(optimizer, args.warmup * steps, args.epochs * steps)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')

    best_acc, best_epoch, bad = -1.0, -1, 0
    ckpt = os.path.join(args.out, 'best.pth')
    history = []
    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for x, y in dl['train']:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).squeeze(1).long()
            x, ya, yb, lam = mixup(x, y)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', enabled=device.type == 'cuda'):
                out = model(x)
                loss = lam * criterion(out, ya) + (1 - lam) * criterion(out, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        yv, pv = predict(model, dl['val'], device)
        val_acc = accuracy_score(yv, pv.argmax(1)) * 100
        history.append({'epoch': epoch + 1, 'train_loss': total_loss / steps,
                        'val_acc': val_acc, 'seconds': time.time() - t0})
        print(f"epoch {epoch + 1:3d}  loss {total_loss / steps:.4f}  val_acc {val_acc:.2f}%  "
              f"lr {scheduler.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s", flush=True)

        if val_acc > best_acc:
            best_acc, best_epoch, bad = val_acc, epoch + 1, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                print(f'early stopping after epoch {epoch + 1}', flush=True)
                break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    yt, pt = predict(model, dl['test'], device)
    pred = pt.argmax(1)
    prec, rec, f1, _ = precision_recall_fscore_support(yt, pred, average='weighted', zero_division=0)
    cm = confusion_matrix(yt, pred)
    results = {
        'model': 'resnet18 (ImageNet-pretrained), 224px, ViT-Tiny recipe',
        'seed': args.seed,
        'best_val_acc': best_acc,
        'best_epoch': best_epoch,
        'epochs_run': len(history),
        'test': {
            'accuracy': accuracy_score(yt, pred),
            'precision_weighted': prec,
            'recall_weighted': rec,
            'f1_weighted': f1,
            'f1_macro': f1_score(yt, pred, average='macro'),
            'balanced_accuracy': balanced_accuracy_score(yt, pred),
            'auc_ovr_macro': roc_auc_score(yt, pt, multi_class='ovr'),
            'per_class_recall': (cm.diagonal() / cm.sum(1)).tolist(),
            'confusion_matrix': cm.tolist(),
        },
        'history': history,
    }
    with open(os.path.join(args.out, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: v for k, v in results['test'].items() if k != 'confusion_matrix'}, indent=2))


if __name__ == '__main__':
    main()
