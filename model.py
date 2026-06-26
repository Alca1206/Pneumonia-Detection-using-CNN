import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2

# ── Constants ────────────────────────────────────────────────────────────────
IMG_SIZE    = 150
THRESHOLD   = 0.1          # tuned for high sensitivity (recall)
CLASS_NAMES = ["PNEUMONIA", "NORMAL"]
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Model ─────────────────────────────────────────────────────────────────────
class PneumoniaCNN(nn.Module):
    def __init__(self):
        super(PneumoniaCNN, self).__init__()

        # block1.0 = Conv2d, block1.1 = BatchNorm2d
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),   # block1.0
            nn.BatchNorm2d(32),                            # block1.1
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25),
        )

        # block2.0 = Conv2d, block2.1 = BatchNorm2d
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # block2.0
            nn.BatchNorm2d(64),                            # block2.1
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25),
        )

        # block3.0 = Conv2d, block3.1 = BatchNorm2d
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1), # block3.0
            nn.BatchNorm2d(128),                           # block3.1
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25),
        )

        # classifier.1 = Linear, classifier.2 = BatchNorm1d, classifier.5 = Linear
        self.classifier = nn.Sequential(
            nn.Flatten(),                                  # classifier.0
            nn.Linear(128 * 18 * 18, 256),                # classifier.1
            nn.BatchNorm1d(256),                           # classifier.2
            nn.ReLU(),                                     # classifier.3
            nn.Dropout(0.5),                               # classifier.4
            nn.Linear(256, 1),                             # classifier.5
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x   # raw logit — no sigmoid here


# ── Load model ────────────────────────────────────────────────────────────────
def load_model(weights_path: str = "best_model.pth") -> PneumoniaCNN:
    model = PneumoniaCNN().to(DEVICE)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    model.eval()
    return model


# ── Preprocess a single image ─────────────────────────────────────────────────
def preprocess_image(image_input) -> torch.Tensor:
    """
    Accepts:
      - file path (str)
      - PIL Image
      - numpy array (H, W) or (H, W, C)

    Returns a (1, 1, IMG_SIZE, IMG_SIZE) float tensor ready for the model.
    """
    if isinstance(image_input, str):
        img = cv2.imread(image_input, cv2.IMREAD_GRAYSCALE)
    elif isinstance(image_input, Image.Image):
        img = np.array(image_input.convert("L"))   # PIL → grayscale numpy
    elif isinstance(image_input, np.ndarray):
        if image_input.ndim == 3:
            img = cv2.cvtColor(image_input, cv2.COLOR_RGB2GRAY)
        else:
            img = image_input
    else:
        raise TypeError(f"Unsupported image type: {type(image_input)}")

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32) / 255.0
    tensor = torch.tensor(img).unsqueeze(0).unsqueeze(0)   # (1, 1, H, W)
    return tensor.to(DEVICE)


# ── Single-image prediction ───────────────────────────────────────────────────
def predict(model: PneumoniaCNN, image_input, threshold: float = THRESHOLD) -> dict:
    """
    Returns a dict with:
      - label       : "PNEUMONIA" or "NORMAL"
      - probability : float  (probability of being NORMAL / class-1)
      - confidence  : float  (0-100 %)
      - pneumonia_risk: float (0-100 %, probability of pneumonia)
    """
    tensor = preprocess_image(image_input)

    with torch.no_grad():
        logit = model(tensor)
        prob_normal = torch.sigmoid(logit).item()   # P(NORMAL)

    prob_pneumonia = 1.0 - prob_normal
    label = "NORMAL" if prob_normal >= threshold else "PNEUMONIA"

    return {
        "label":          label,
        "probability":    prob_normal,
        "confidence":     max(prob_normal, prob_pneumonia) * 100,
        "pneumonia_risk": prob_pneumonia * 100,
        "normal_prob":    prob_normal * 100,
    }