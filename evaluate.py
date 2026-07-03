"""
Plant Disease Detection - Evaluation & Plots
Generates:
  - results/confusion_matrix.png
  - results/training_curves.png
  - results/classification_report.txt
"""

import os
import json
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import (classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

RESULTS_DIR = "results"
MODEL_DIR   = "models"
DATA_DIR    = "data/PlantVillage"
BATCH_SIZE  = 32
DEVICE      = "mps" if torch.backends.mps.is_available() else \
              "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Load class names ─────────────────────────
with open(os.path.join(MODEL_DIR, "class_names.json")) as f:
    class_names = json.load(f)
num_classes = len(class_names)

# ── Load model ───────────────────────────────
model = models.efficientnet_b0(weights=None)
in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(p=0.3, inplace=True),
    nn.Linear(in_features, num_classes),
)
model.load_state_dict(torch.load(
    os.path.join(MODEL_DIR, "best_model.pth"), map_location=DEVICE))
model.eval().to(DEVICE)

# ── Test split (same seed as train.py) ───────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
full_ds = datasets.ImageFolder(DATA_DIR, transform=transform)
n_total = len(full_ds)
n_val   = int(n_total * 0.15)
n_test  = int(n_total * 0.10)
n_train = n_total - n_val - n_test
_, _, test_ds = random_split(
    full_ds, [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(42)
)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

# ── Collect predictions ───────────────────────
all_preds, all_labels = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        preds  = model(images).argmax(1).cpu()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)
accuracy   = (all_preds == all_labels).mean() * 100
print(f"Test accuracy: {accuracy:.2f}%")

# ── Classification report ─────────────────────
report = classification_report(all_labels, all_preds,
                                target_names=class_names)
report_path = os.path.join(RESULTS_DIR, "classification_report.txt")
with open(report_path, "w") as f:
    f.write(f"Test Accuracy: {accuracy:.2f}%\n\n")
    f.write(report)
print(f"Classification report saved -> {report_path}")

# ── Confusion matrix ──────────────────────────
cm = confusion_matrix(all_labels, all_preds)
fig, ax = plt.subplots(figsize=(20, 18))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, xticks_rotation=90, colorbar=False, cmap="Blues")
ax.set_title(f"Confusion Matrix  (Test Acc: {accuracy:.1f}%)", fontsize=14)
plt.tight_layout()
cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=120)
plt.close()
print(f"Confusion matrix saved -> {cm_path}")

# ── Training curves ───────────────────────────
history_path = os.path.join(RESULTS_DIR, "history.json")
if os.path.exists(history_path):
    with open(history_path) as f:
        data = json.load(f)
    h = data["history"]

    epochs = range(1, len(h["train_acc"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(epochs, h["train_acc"], label="Train")
    ax1.plot(epochs, h["val_acc"],   label="Validation")
    ax1.axhline(90, color="red", linestyle="--", linewidth=0.8, label="90% target")
    ax1.set_title("Accuracy over Epochs")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy (%)")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, h["train_loss"], label="Train")
    ax2.plot(epochs, h["val_loss"],   label="Validation")
    ax2.set_title("Loss over Epochs")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    curves_path = os.path.join(RESULTS_DIR, "training_curves.png")
    plt.savefig(curves_path, dpi=120)
    plt.close()
    print(f"Training curves saved -> {curves_path}")

print("\nAll evaluation outputs saved to results/")
