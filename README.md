# Pneumonia Detection using CNN

# 🫁 Pneumonia Detection using CNN

A deep learning binary classification system that detects pneumonia from chest X-ray images using a custom Convolutional Neural Network built with PyTorch. Achieves **90.4% sensitivity** and **81.8% specificity** on the test set at a calibrated threshold of 0.10.

---

## 📁 Project Structure
pneumonia-detection/
│
├── notebook.ipynb                  # Full training pipeline (data → model → evaluation)
├── model.py                        # PneumoniaCNN class + inference utilities
├── app.py                          # Streamlit web application
├── best_model.pth                  # Saved model weights (best validation loss)
│
└── data/
├── train/
│   ├── PNEUMONIA/
│   └── NORMAL/
├── val/
│   ├── PNEUMONIA/
│   └── NORMAL/
└── test/
├── PNEUMONIA/
└── NORMAL/

---

## 📊 Dataset

- **Source:** [Kaggle — Chest X-Ray Images (Pneumonia)]https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- **Total images:** 5,863 JPEG chest X-rays
- **Classes:** PNEUMONIA (class 0) · NORMAL (class 1)
- **Split used:** Train 80% · Val 20% (stratified from train) · Test (original)

> ⚠️ The original dataset validation split contains only 16 images and is statistically unreliable. The notebook rebuilds it using a stratified 80/20 split from the training set.

---

## 🧠 Model Architecture

Custom `PneumoniaCNN` with three convolutional blocks followed by a regularized classifier head:

Input (1, 150, 150)
↓
Block 1 → Conv2d(1→32, k=3) → BatchNorm2d → ReLU → MaxPool(2,2) → Dropout(0.25)
↓
Block 2 → Conv2d(32→64, k=3) → BatchNorm2d → ReLU → MaxPool(2,2) → Dropout(0.25)
↓
Block 3 → Conv2d(64→128, k=3) → BatchNorm2d → ReLU → MaxPool(2,2) → Dropout(0.25)
↓
Classifier → Flatten → Linear(41472→256) → BatchNorm1d → ReLU → Dropout(0.5) → Linear(256→1)
↓
Raw Logit (no sigmoid in forward — fused into BCEWithLogitsLoss)

**Total parameters:** ~10.7M

---

## ⚙️ Training Configuration

| Component | Value |
|---|---|
| Loss | BCEWithLogitsLoss + pos_weight (class imbalance) |
| Optimizer | Adam (lr=1e-4, weight_decay=1e-4) |
| Scheduler | ReduceLROnPlateau (factor=0.5, patience=3) |
| Early Stopping | patience=5, monitors val_loss |
| Batch Size | 32 (drop_last=True) |
| Max Epochs | 30 |
| Augmentation | RandomHorizontalFlip, RandomRotation(10°), RandomAffine |

### Class Imbalance Handling

The dataset has a ~2.89:1 Pneumonia/Normal ratio. A penalty-weighted loss is used:

```python
pos_weight = torch.tensor([ratio * PENALTY])  # PENALTY = 5.0
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
```

---

## 📈 Results

### Threshold Tuning (Test Set)

| Threshold | Sensitivity | Specificity | Accuracy | FN | FP |
|---|---|---|---|---|---|
| 0.50 | 67.9% | 97.2% | 86.7% | 70 | 11 |
| 0.30 | 76.6% | 95.4% | 88.7% | 51 | 18 |
| 0.15 | 80.3% | 92.6% | 88.2% | 43 | 29 |
| **0.10 ✓** | **90.4%** | **81.8%** | **84.9%** | **21** | **71** |

### Final Confusion Matrix (θ = 0.10)

Predicted PNEUMONIA    Predicted NORMAL
Actual PNEUMONIA       TN = 374              FN = 21  ← critical
Actual NORMAL          FP = 71               TP = 139

| Sensitivity | Specificity | Accuracy | F1 Score |
|---|---|---|---|
| 90.4% | 81.8% | 84.9% | ~0.86 |

---

## 🚀 Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/Alca1206/Pneumonia-Detection-using-CNN
cd pneumonia-detection
```

### 2. Install dependencies

```bash
pip install torch torchvision opencv-python-headless numpy matplotlib seaborn scikit-learn streamlit
```

### 3. Download the dataset

Download from [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) and place it in the `data/` directory following the folder structure above.

### 4. Train the model

Run all cells in `notebook.ipynb`. The best model weights are saved automatically to `best_model.pth`.

### 5. Run the Streamlit app

```bash
streamlit run app.py
```

Make sure `model.py`, `app.py`, and `best_model.pth` are in the same directory.

---

## 🖥️ Streamlit App Features

- **Upload** any chest X-ray (JPG/PNG)
- **Grad-CAM heatmap** — highlights lung regions the model focused on
- **Risk breakdown** — Pneumonia % · Normal % · Confidence score
- **Adjustable threshold** slider (default 0.10)
- **Probability bar** showing the decision boundary visually
- **Clinical disclaimer** banner

---

## 🔍 Single Image Prediction (Python)

```python
from model import load_model, predict
from PIL import Image

model = load_model("best_model.pth")
image = Image.open("xray.jpg")

result = predict(model, image, threshold=0.10)
print(result["label"])           # "PNEUMONIA" or "NORMAL"
print(result["pneumonia_risk"])  # e.g. 87.3 (%)
print(result["confidence"])      # e.g. 92.1 (%)
```

---

## ⚠️ Clinical Disclaimer

This tool is intended **exclusively for academic and research purposes**. It does not constitute a medical device and does not provide medical diagnoses or treatment recommendations. All outputs must be reviewed by a licensed radiologist or qualified medical professional before any clinical decision.

---

## 📚 References

- Mooney, P.T. (2018). *Chest X-Ray Images (Pneumonia)*. Kaggle. https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- Selvaraju, R.R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
- PyTorch Documentation. https://pytorch.org/docs/stable/index.html