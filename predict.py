"""
Plant Disease Detection - Predict a single image
Usage:
    python predict.py path/to/leaf_image.jpg
"""

import sys
import json
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

MODEL_PATH      = "models/best_model.pth"
CLASS_NAMES_PATH = "models/class_names.json"

DEVICE = "mps" if torch.backends.mps.is_available() else \
         "cuda" if torch.cuda.is_available() else "cpu"

# Load class names
with open(CLASS_NAMES_PATH) as f:
    class_names = json.load(f)
num_classes = len(class_names)

# Load model
model = models.efficientnet_b0(weights=None)
in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(p=0.3, inplace=True),
    nn.Linear(in_features, num_classes),
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval().to(DEVICE)

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def predict(image_path: str) -> None:
    img    = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0]

    top5_probs, top5_idxs = probs.topk(5)

    print(f"\nImage : {image_path}")
    print("─" * 45)
    print(f"  Prediction : {class_names[top5_idxs[0]]}")
    print(f"  Confidence : {top5_probs[0]*100:.1f}%")
    print("\nTop-5 predictions:")
    for i, (idx, prob) in enumerate(zip(top5_idxs, top5_probs), 1):
        print(f"  {i}. {class_names[idx]:<40} {prob*100:.1f}%")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)
    predict(sys.argv[1])
