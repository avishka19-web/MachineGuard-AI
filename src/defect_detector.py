
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


# --------------------------------------------------
# 1. PROJECT PATHS AND DEVICE
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "trained"

METADATA_PATH = MODEL_DIR / "class_mapping.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# 2. CUSTOM CNN ARCHITECTURE
# Must match the architecture trained in Colab
# --------------------------------------------------

class CustomCNN(nn.Module):

    def __init__(self, num_classes=6):
        super(CustomCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 14 * 14, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# --------------------------------------------------
# 3. IMAGE PREPROCESSING
# Same size and normalization used during training
# --------------------------------------------------

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# 4. LOAD TRAINED MODEL
# --------------------------------------------------

def load_defect_model():

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    classes = metadata["classes"]
    selected_model = metadata["selected_model"]

    model_key = selected_model.lower().replace("-", "_").replace(" ", "_")

    if "mobilenet" in model_key:

        checkpoint_path = MODEL_DIR / "mobilenet_v2_best.pth"

        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            len(classes)
        )

        model_name = "MobileNetV2"

    elif "custom" in model_key or "cnn" in model_key:

        checkpoint_path = MODEL_DIR / "custom_cnn_best.pth"

        model = CustomCNN(num_classes=len(classes))

        model_name = "Custom CNN"

    else:
        raise ValueError(
            f"Unknown selected model in metadata: {selected_model}"
        )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    state_dict = checkpoint.get("model_state_dict", checkpoint)

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model, classes, model_name


# --------------------------------------------------
# 5. PREDICT DEFECT FROM AN IMAGE
# --------------------------------------------------

def predict_defect(image):

    model, classes, model_name = load_defect_model()

    if isinstance(image, (str, Path)):
        image = Image.open(image)

    image = image.convert("RGB")

    input_tensor = IMAGE_TRANSFORM(image)
    input_tensor = input_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities, dim=1
        )

    predicted_class = classes[predicted_index.item()]

    probability_values = probabilities[0].cpu().tolist()

    class_probabilities = {
        classes[i]: round(probability_values[i] * 100, 2)
        for i in range(len(classes))
    }

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence.item() * 100, 2),
        "probabilities": class_probabilities,
        "model_name": model_name
    }
