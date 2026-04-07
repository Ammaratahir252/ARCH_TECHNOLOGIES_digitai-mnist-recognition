# DigitAI — MNIST Digit Recognition

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Flask](https://img.shields.io/badge/Flask-2.x-lightgrey)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)


## Models (scikit-learn only — no deep learning)

| Model | Description |
|-------|-------------|
| MLP Neural Network | 2-layer perceptron (256 → 128 neurons) |
| Random Forest | 100 decision trees ensemble |
| K-Nearest Neighbors | Distance-based, k=3 |

---

## Project Structure

```
mnist_app/
├── app.py               # Flask backend + ML training pipeline
├── requirements.txt     # Dependencies
├── README.md
├── .gitignore
└── templates/
    ├── base.html        # Shared layout + sidebar nav
    ├── index.html       # Draw & Predict page  ( / )
    ├── metrics.html     # Model evaluation     ( /metrics )
    └── history.html     # Prediction history   ( /history )
```

---

## Setup & Run

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/digitai-mnist-recognition.git
cd digitai-mnist-recognition

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
python app.py
```

Browser opens automatically at `http://127.0.0.1:5000`

> First run downloads MNIST from sklearn (~11MB) and trains 3 models.
> Takes about 1–2 minutes. Subsequent runs are instant.

---

## Pages

| Page | URL | Description |
|------|-----|-------------|
| Draw & Predict | `/` | Canvas to draw digit → instant prediction |
| Metrics | `/metrics` | Accuracy, confusion matrix, per-digit breakdown |
| History | `/history` | All past predictions with filter by digit |

---

## ML Pipeline

```
MNIST dataset  (70,000 images, 28×28 = 784 features)
      ↓
Normalize pixels to [0, 1]
      ↓
80% train / 20% test  (stratified split)
      ↓
Train: MLP + Random Forest + KNN
      ↓
Evaluate on test set → Accuracy + Confusion Matrix
      ↓
Canvas drawing → preprocess to 28×28 → predict
```

## Canvas Preprocessing

```
User draws on 280×280 black canvas (white strokes)
      ↓  composite on black background
      ↓  threshold to remove noise (< 30 → 0)
      ↓  crop tight to digit bounding box
      ↓  resize to 20×20 preserving aspect ratio
      ↓  pad to 28×28 centered
      ↓  gaussian blur to smooth edges
      ↓  normalize to [0, 1]
      ↓  model predicts digit
```
