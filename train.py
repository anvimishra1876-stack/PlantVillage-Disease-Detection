"""
Plant Disease Detection - Training Script
EfficientNet-B0 (Transfer Learning)
"""

import os
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split


def main():
    # ─────────────────────────────────────────────
    # CONFIG
    # ─────────────────────────────────────────────
    DATA_DIR    = "data/PlantVillage"
    MODEL_DIR   = "models"
    RESULTS_DIR = "results"
    BATCH_SIZE  = 32
    LR          = 1e-3
    VAL_SPLIT   = 0.15
    TEST_SPLIT  = 0.10

    
    NUM_WORKERS = 0

    DEVICE = "mps" if torch.backends.mps.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Using device: {DEVICE}")

    # ─────────────────────────────────────────────
    # TRANSFORMS
    # ─────────────────────────────────────────────
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    # ─────────────────────────────────────────────
    # DATASET
    # ─────────────────────────────────────────────
    print("\nLoading dataset...")
    full_dataset = datasets.ImageFolder(DATA_DIR)

    class_names = full_dataset.classes
    num_classes = len(class_names)

    print(f"Classes: {num_classes}")
    print(f"Images : {len(full_dataset)}")

    # Save class names
    with open(os.path.join(MODEL_DIR, "class_names.json"), "w") as f:
        json.dump(class_names, f, indent=2)

    # Split dataset
    n_total = len(full_dataset)
    n_val   = int(n_total * VAL_SPLIT)
    n_test  = int(n_total * TEST_SPLIT)
    n_train = n_total - n_val - n_test

    train_data, val_data, test_data = random_split(
        full_dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(42)
    )

    train_data.dataset.transform = train_transform
    val_data.dataset.transform   = val_transform
    test_data.dataset.transform  = val_transform

    # 🔴 FIX: num_workers=0
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=NUM_WORKERS)
    val_loader   = DataLoader(val_data, batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=NUM_WORKERS)
    test_loader  = DataLoader(test_data, batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=NUM_WORKERS)

    print(f"Train/Val/Test: {n_train}/{n_val}/{n_test}")

    # ─────────────────────────────────────────────
    # MODEL
    # ─────────────────────────────────────────────
    print("\nBuilding model...")
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

    # Freeze backbone
    for param in model.parameters():
        param.requires_grad = False

    # Replace classifier
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes)
    )

    model = model.to(DEVICE)

    # ─────────────────────────────────────────────
    # LOSS / OPTIMIZER
    # ─────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.classifier.parameters(), lr=LR)
    scheduler = CosineAnnealingLR(optimizer, T_max=5)

    # ─────────────────────────────────────────────
    # HELPER FUNCTION
    # ─────────────────────────────────────────────
    def run_epoch(loader, training=True):
        model.train() if training else model.eval()

        total_loss, correct, total = 0, 0, 0

        with torch.set_grad_enabled(training):
            for images, labels in loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)

                if training:
                    optimizer.zero_grad()

                outputs = model(images)
                loss = criterion(outputs, labels)

                if training:
                    loss.backward()
                    optimizer.step()

                total_loss += loss.item() * images.size(0)
                correct += (outputs.argmax(1) == labels).sum().item()
                total += images.size(0)

        return total_loss / total, 100 * correct / total

    # ─────────────────────────────────────────────
    # PHASE 1: Train classifier
    # ─────────────────────────────────────────────
    print("\n--- Phase 1: Training classifier head ---")

    best_val_acc = 0.0

    for epoch in range(5):
        tr_loss, tr_acc = run_epoch(train_loader, True)
        va_loss, va_acc = run_epoch(val_loader, False)

        scheduler.step()

        print(f"Epoch {epoch+1}/5 | Train {tr_acc:.1f}% | Val {va_acc:.1f}%")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "best_model.pth"))

    # ─────────────────────────────────────────────
    # PHASE 2: Fine-tuning
    # ─────────────────────────────────────────────
    print("\n--- Phase 2: Fine-tuning full network ---")

    for param in model.parameters():
        param.requires_grad = True

    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=10)

    for epoch in range(10):
        tr_loss, tr_acc = run_epoch(train_loader, True)
        va_loss, va_acc = run_epoch(val_loader, False)

        scheduler.step()

        print(f"Epoch {epoch+1}/10 | Train {tr_acc:.1f}% | Val {va_acc:.1f}%")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "best_model.pth"))
            print(f"New best saved: {va_acc:.2f}%")

    # ─────────────────────────────────────────────
    # TEST
    # ─────────────────────────────────────────────
    print("\n--- Testing ---")

    model.load_state_dict(torch.load(
        os.path.join(MODEL_DIR, "best_model.pth"),
        map_location=DEVICE
    ))

    _, test_acc = run_epoch(test_loader, False)

    print(f"Test Accuracy: {test_acc:.2f}%")

    print("\nDone!")


# 🔴 CRITICAL FIX (prevents multiprocessing crash)
if __name__ == "__main__":
    main()