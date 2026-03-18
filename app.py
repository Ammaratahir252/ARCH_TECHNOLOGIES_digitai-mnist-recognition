from flask import Flask, render_template, request, jsonify
import numpy as np
import base64, io, threading, webbrowser, os
from datetime import datetime
from PIL import Image, ImageOps, ImageFilter

# scikit-learn models (no deep learning — as per task requirements)
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report)
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

# ── Global state ──────────────────────────────────────────────────
models_ready       = False
trained_models     = {}      # {name: model}
scaler             = None
model_metrics      = {}
prediction_history = []

# ── Load & preprocess MNIST ───────────────────────────────────────
def load_mnist():
    print("[..] Loading MNIST dataset from sklearn...")
    try:
        mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
        X, y  = mnist.data, mnist.target.astype(int)
        print(f"[OK] MNIST loaded: {X.shape[0]:,} samples, {X.shape[1]} features")
        return X, y
    except Exception as e:
        print(f"[!!] MNIST load failed: {e}")
        print("[..] Generating synthetic digit data as fallback...")
        return make_synthetic_mnist()

def make_synthetic_mnist(n=10000):
    """
    Synthetic fallback: create simple 28x28 patterns per digit.
    Not as good as real MNIST but sufficient for demo.
    """
    np.random.seed(42)
    X, y = [], []
    for digit in range(10):
        for _ in range(n // 10):
            img  = np.random.rand(28, 28) * 0.15          # background noise
            # Draw a rough digit pattern
            cx, cy = 14, 14
            if digit == 0:
                for a in np.linspace(0, 2*np.pi, 40):
                    r, c = int(cy + 8*np.sin(a)), int(cx + 6*np.cos(a))
                    if 0 <= r < 28 and 0 <= c < 28: img[r,c] = 1.0
            elif digit == 1:
                for r in range(6, 22): img[r, 14] = 1.0
            elif digit == 7:
                for c in range(8, 20): img[6, c] = 1.0
                for i in range(15): img[6+i, 20-i//2] = 1.0
            else:
                # Generic: vertical bar + horizontal lines
                for r in range(6, 22): img[r, 12+digit%4] = 0.9
                img[7, 8:18] = 0.9; img[14, 8:18] = 0.7
            img += np.random.rand(28, 28) * 0.1
            X.append(img.flatten())
            y.append(digit)
    X, y = np.array(X), np.array(y)
    idx  = np.random.permutation(len(X))
    return X[idx] * 255, y[idx]

# ── Preprocess images ─────────────────────────────────────────────
def preprocess_X(X):
    """Normalize pixel values to [0, 1]."""
    return X.astype(np.float32) / 255.0

# ── Train models ──────────────────────────────────────────────────
def train_all():
    global trained_models, scaler, model_metrics, models_ready

    print("\n" + "="*52)
    print("  Task 2: MNIST Digit Recognition")
    print("  ARCH Technologies — ML Internship")
    print("="*52)

    X, y = load_mnist()

    # Use 12,000 samples for speed (still enough for good accuracy)
    MAX_SAMPLES = 12000
    if len(X) > MAX_SAMPLES:
        idx = np.random.RandomState(42).permutation(len(X))[:MAX_SAMPLES]
        X, y = X[idx], y[idx]
        print(f"[..] Using {MAX_SAMPLES:,} samples for training speed")

    # Preprocess
    X = preprocess_X(X)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"[OK] Train: {len(X_train):,} | Test: {len(X_test):,} | Features: {X_train.shape[1]}")

    # All models receive raw [0,1] pixels — no StandardScaler.
    # This ensures canvas input (also normalized to [0,1]) matches training.
    model_defs = {
        "MLP Neural Network": MLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation='relu',
            max_iter=40,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            verbose=False,
            learning_rate_init=0.001,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            random_state=42,
            n_jobs=-1,
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=3,
            n_jobs=-1,
        ),
    }

    for name, clf in model_defs.items():
        print(f"[..] Training {name}...")
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        cm  = confusion_matrix(y_test, y_pred)

        # Per-digit accuracy
        per_digit = {}
        for d in range(10):
            mask = y_test == d
            if mask.sum() > 0:
                per_digit[str(d)] = round(accuracy_score(y_test[mask], y_pred[mask]) * 100, 1)

        trained_models[name] = {"clf": clf}
        model_metrics[name]  = {
            "accuracy":  round(acc * 100, 1),
            "cm":        cm.tolist(),
            "per_digit": per_digit,
        }
        print(f"[OK] {name:22s}  Acc: {acc*100:.1f}%")

    # Dataset stats
    model_metrics["_dataset"] = {
        "total":      len(X),
        "train_size": len(X_train),
        "test_size":  len(X_test),
        "classes":    10,
        "features":   X_train.shape[1],
    }

    models_ready = True
    print("="*52)
    print("  All models ready!")
    print("  http://127.0.0.1:5000")
    print("="*52 + "\n")

# ── Image preprocessing for drawn input ───────────────────────────
def process_canvas_image(data_url: str) -> np.ndarray:
    """
    Convert base64 canvas PNG → 28×28 float array matching MNIST format.

    Canvas is BLACK background with WHITE strokes.
    MNIST is also BLACK background with WHITE digit values.
    So we do NOT invert — we just crop, resize, and normalize.

    Steps:
      1. Decode base64 PNG
      2. Flatten to grayscale (canvas already has black bg, white strokes)
      3. Threshold to remove noise
      4. Crop to digit bounding box
      5. Resize to 20×20, pad to 28×28 centered
      6. Normalize to [0, 1]
    """
    header, encoded = data_url.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    img       = Image.open(io.BytesIO(img_bytes)).convert("RGBA")

    # Composite onto BLACK background (canvas is dark)
    bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
    bg.paste(img, mask=img.split()[3])
    img = bg.convert("L")

    img_arr = np.array(img, dtype=np.float32)

    # Hard threshold — keep only clearly drawn pixels
    img_arr[img_arr < 30] = 0.0

    # Crop tight to the digit bounding box
    rows = np.any(img_arr > 0, axis=1)
    cols = np.any(img_arr > 0, axis=0)

    if rows.any() and cols.any():
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        # Add small padding around the digit
        pad = 10
        rmin = max(0, rmin - pad)
        rmax = min(img_arr.shape[0] - 1, rmax + pad)
        cmin = max(0, cmin - pad)
        cmax = min(img_arr.shape[1] - 1, cmax + pad)

        cropped = img_arr[rmin:rmax+1, cmin:cmax+1]

        # Resize to 20×20 keeping aspect ratio
        h, w = cropped.shape
        if h > 0 and w > 0:
            pil_crop = Image.fromarray(cropped.astype(np.uint8))

            # Scale so the longest side = 20
            scale = 20.0 / max(h, w)
            new_h = max(1, int(round(h * scale)))
            new_w = max(1, int(round(w * scale)))
            pil_crop = pil_crop.resize((new_w, new_h), Image.LANCZOS)
            pil_crop = pil_crop.filter(ImageFilter.GaussianBlur(radius=0.5))

            # Paste centered into 28×28 black canvas
            final = Image.new("L", (28, 28), 0)
            paste_x = (28 - new_w) // 2
            paste_y = (28 - new_h) // 2
            final.paste(pil_crop, (paste_x, paste_y))
            img_arr = np.array(final, dtype=np.float32)
        else:
            img_arr = np.zeros((28, 28), dtype=np.float32)
    else:
        img_arr = np.zeros((28, 28), dtype=np.float32)

    # Normalize to [0, 1] — same as training data
    img_arr = img_arr / 255.0

    return img_arr

# ── Routes ────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/metrics")
def metrics_page():
    return render_template("metrics.html")

@app.route("/history")
def history_page():
    return render_template("history.html",
                           history=list(reversed(prediction_history)))

@app.route("/api/status")
def api_status():
    return jsonify({
        "ready":   models_ready,
        "metrics": model_metrics,
        "models":  list(trained_models.keys()),
    })

@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not models_ready:
        return jsonify({"error": "Models not ready yet"}), 503

    data     = request.get_json()
    img_data = data.get("image", "")
    model_n  = data.get("model", "MLP Neural Network")

    if not img_data:
        return jsonify({"error": "No image data"}), 400
    if model_n not in trained_models:
        return jsonify({"error": "Unknown model"}), 400

    # Preprocess canvas drawing
    img_arr = process_canvas_image(img_data)
    flat    = img_arr.flatten().reshape(1, -1)

    clf  = trained_models[model_n]["clf"]
    pred = int(clf.predict(flat)[0])
    proba    = clf.predict_proba(flat)[0]

    # Top-3 predictions
    top3_idx  = np.argsort(proba)[::-1][:3]
    top3      = [{"digit": int(i), "prob": round(float(proba[i]) * 100, 1)} for i in top3_idx]
    all_proba = [round(float(p) * 100, 1) for p in proba]

    entry = {
        "id":         len(prediction_history) + 1,
        "predicted":  pred,
        "confidence": round(float(proba[pred]) * 100, 1),
        "top3":       top3,
        "model":      model_n,
        "timestamp":  datetime.now().strftime("%b %d · %H:%M:%S"),
    }
    prediction_history.append(entry)

    return jsonify({
        "predicted":  pred,
        "confidence": round(float(proba[pred]) * 100, 1),
        "top3":       top3,
        "all_proba":  all_proba,
        "model":      model_n,
    })

@app.route("/api/history")
def api_history():
    return jsonify(list(reversed(prediction_history)))

@app.route("/api/history/clear", methods=["POST"])
def api_clear():
    prediction_history.clear()
    return jsonify({"ok": True})

# ── Launch ────────────────────────────────────────────────────────
def open_browser():
    webbrowser.open("http://127.0.0.1:5000")

if __name__ == "__main__":
    train_all()
    threading.Timer(1.2, open_browser).start()
    app.run(debug=False, port=5000, use_reloader=False)