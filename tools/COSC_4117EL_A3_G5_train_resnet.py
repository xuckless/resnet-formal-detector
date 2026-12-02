# -*- coding: utf-8 -*-
"""
COSC-4117EL Assignment 3 - train the ResNet dress-code classifier.

Transfer learning from an ImageNet pre-trained ResNet (based on the course
sample CNN_ResNet_Sample.py), in two stages:
  stage 1: freeze the backbone, train only the new 5-way final layer
  stage 2: unfreeze the last two residual stages and fine-tune at a low
           learning rate, so the high-level features adapt to clothing

The best checkpoint (highest validation macro-F1) is saved to
runs/resnet/best.pth together with the class list.

Usage: python COSC_4117EL_A3_G5_train_resnet.py [--arch resnet18] [--epochs-head 4] [--epochs-fine 12]

Generative AI note: this file was written with the help of Claude (Anthropic).
"""

import argparse
import json
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.datasets import ImageFolder

from COSC_4117EL_A3_G5_common import CLASSES, IMAGENET_MEAN, IMAGENET_STD, RUNS, SPLITS, pick_device

# Training-time augmentation: imitate what varies between webcams and rooms
# (framing, lighting, colour cast, blur, things in front of the body).
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.75, 1.33)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(8),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
    transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
])

# Evaluation / live inference: no randomness, just resize and normalise.
eval_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def class_ordered_folder(path, transform):
    """ImageFolder whose label indices follow common.CLASSES, not the alphabet."""
    dataset = ImageFolder(str(path), transform=transform)
    remap = {dataset.class_to_idx[c]: CLASSES.index(c) for c in dataset.classes}
    dataset.samples = [(file, remap[label]) for file, label in dataset.samples]
    dataset.targets = [label for _, label in dataset.samples]
    return dataset


def build_model(arch, num_classes=len(CLASSES)):
    """Pre-trained ResNet with its final layer replaced by a num_classes-way one."""
    constructor = {"resnet18": models.resnet18, "resnet34": models.resnet34,
                   "resnet50": models.resnet50, "resnet101": models.resnet101,
                   "resnet152": models.resnet152}[arch]
    model = constructor(weights="IMAGENET1K_V1")
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over the data. Trains when an optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, truths, predictions = 0.0, [], []
    with torch.set_grad_enabled(training):
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            truths.extend(labels.tolist())
            predictions.extend(outputs.argmax(1).tolist())
    macro_f1 = f1_score(truths, predictions, average="macro")
    return total_loss / len(truths), macro_f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="resnet18")
    parser.add_argument("--epochs-head", type=int, default=4)
    parser.add_argument("--epochs-fine", type=int, default=12)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--unfreeze", default="last2", choices=["last2", "all"],
                        help="which residual stages to fine-tune in stage 2")
    parser.add_argument("--name", default="resnet", help="output folder inside runs/")
    args = parser.parse_args()

    device = pick_device()
    out_dir = RUNS / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    train_set = class_ordered_folder(SPLITS / "train", train_transforms)
    val_set = class_ordered_folder(SPLITS / "val", eval_transforms)
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True, num_workers=4,
                              persistent_workers=True)
    val_loader = DataLoader(val_set, batch_size=64, num_workers=2, persistent_workers=True)

    # Weight the loss so that smaller classes are not ignored.
    counts = torch.bincount(torch.tensor(train_set.targets), minlength=len(CLASSES)).float()
    weights = (counts.sum() / (len(CLASSES) * counts.clamp(min=1))).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    print("train images per class:", dict(zip(CLASSES, counts.int().tolist())))

    model = build_model(args.arch).to(device)
    history, best_f1 = [], -1.0
    start = time.time()

    def fit(epochs, optimizer, stage):
        nonlocal best_f1
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        for epoch in range(epochs):
            train_loss, train_f1 = run_epoch(model, train_loader, criterion, device, optimizer)
            val_loss, val_f1 = run_epoch(model, val_loader, criterion, device)
            scheduler.step()
            history.append({"stage": stage, "epoch": epoch + 1, "train_loss": train_loss,
                            "train_f1": train_f1, "val_loss": val_loss, "val_f1": val_f1})
            print(f"[{stage}] epoch {epoch+1}/{epochs}  train loss {train_loss:.3f} "
                  f"f1 {train_f1:.3f} | val loss {val_loss:.3f} f1 {val_f1:.3f}")
            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save({"state_dict": model.state_dict(), "arch": args.arch,
                            "classes": CLASSES}, out_dir / "best.pth")

    # Stage 1: backbone frozen, only the new final layer learns.
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True
    fit(args.epochs_head, optim.Adam(model.fc.parameters(), lr=1e-3), "head")

    # Stage 2: also fine-tune the last two residual stages, gently.
    # Earlier stages hold more general features, so they get smaller steps.
    stage_lrs = {"layer3": 5e-5, "layer4": 1e-4}
    if args.unfreeze == "all":
        stage_lrs.update({"layer1": 1e-5, "layer2": 2e-5})
    groups = [{"params": model.fc.parameters(), "lr": 5e-4}]
    for stage, lr in stage_lrs.items():
        block = getattr(model, stage)
        for param in block.parameters():
            param.requires_grad = True
        groups.append({"params": block.parameters(), "lr": lr})
    optimizer = optim.AdamW(groups, weight_decay=1e-2)
    fit(args.epochs_fine, optimizer, "fine-tune")

    minutes = (time.time() - start) / 60
    with open(out_dir / "history.json", "w") as handle:
        json.dump({"history": history, "minutes": minutes, "device": str(device),
                   "arch": args.arch, "unfreeze": args.unfreeze}, handle, indent=2)
    print(f"done in {minutes:.1f} min on {device}; best val macro-F1 {best_f1:.3f}")


if __name__ == "__main__":
    main()
