# Handwritten Digit Recognition

**Project Domain / Category:** Image Processing  

A complete handwritten digit recognition system using deep learning. It classifies digits 0–9 from images via a Convolutional Neural Network (CNN), with a **desktop GUI** (Tkinter), a **web interface** (Flask + frontend), real-time webcam support, and SQLite logging.

---

## Abstract

This project implements a system that:

- Trains a CNN on the MNIST dataset (and supports optional datasets like USPS/Kanji).
- Applies image preprocessing (resize, normalization, optional thresholding).
- Exposes a **desktop app** (draw/upload/webcam) and a **web app** (draw/upload) with real-time recognition.
- Logs every prediction to a SQLite database for analysis.
- Evaluates performance with precision, recall, F1-score, and confusion matrix.

Use cases: automated form processing, bank check verification, postal code recognition.

---

## Functional Requirements (Covered)

| Requirement | Implementation |
|-------------|----------------|
| Data collection & preprocessing | `src/data_loader.py`, `src/preprocessing.py` — MNIST load, resize, normalization, noise reduction (threshold) |
| CNN model | `src/models.py` — CNN with Conv2D, BatchNorm, Dropout; optional ResNet/VGG16 transfer learning |
| Training | `src/train.py` — TensorFlow/Keras training with EarlyStopping, ModelCheckpoint, ReduceLROnPlateau |
| Desktop UI | `src/desktop_app.py` — Tkinter: draw canvas, upload image, webcam real-time recognition, confidence display |
| Web UI | Flask backend (`app.py`) + `templates/`, `static/` — upload and canvas draw, prediction + confidence |
| Real-time recognition | Desktop: webcam ROI; Web: draw then “Predict” |
| Database | `src/db.py` — SQLite `predictions` table, log and fetch recent results |
| Performance evaluation | `src/evaluate.py` — precision, recall, F1-score, classification report, confusion matrix |

---

## Tools and Technologies

- **Language:** Python  
- **Deep Learning:** TensorFlow / Keras  
- **Image processing:** OpenCV, Pillow  
- **Backend (web):** Flask  
- **Desktop GUI:** Tkinter  
- **Database:** SQLite  
- **Metrics:** scikit-learn, matplotlib  
- **Dataset:** MNIST (Keras built-in); hooks for USPS/Kanji (see `src/data_loader.py`)

---

## Project Structure

```
FYP/
├── app.py                 # Flask web backend (run this for web UI)
├── requirements.txt
├── README.md
├── README.txt             # Short usage notes
├── templates/
│   └── index.html         # Web frontend (draw + upload)
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── app.js
├── src/
│   ├── __init__.py
│   ├── config.py          # Paths, image size, DB path
│   ├── data_loader.py     # MNIST, USPS, Kanji loaders
│   ├── preprocessing.py  # Resize, normalize, threshold
│   ├── models.py          # CNN, ResNet/VGG16 transfer
│   ├── train.py           # Train CNN on MNIST
│   ├── evaluate.py        # Precision, recall, F1, confusion matrix
│   ├── db.py              # SQLite log/fetch predictions
│   ├── inference.py       # Load model, predict, log to DB
│   └── desktop_app.py     # Tkinter desktop app
└── artifacts/             # Created at runtime
    ├── models/            # Saved .h5 models
    ├── logs/              # Confusion matrix images, etc.
    └── digit_recognition.db
```

---

## Setup

### 1. Create virtual environment and install dependencies

**Windows (PowerShell):**

```powershell
cd d:\Projects\FYP
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
cd /path/to/FYP
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Train the model (required before prediction)

```bash
python -m src.train
```

- Downloads MNIST automatically.
- Saves best model to `artifacts/models/cnn_mnist.h5`.
- Saves confusion matrix under `artifacts/logs/`.

### 3. (Optional) Evaluate the model

```bash
python -m src.evaluate
```

Prints test accuracy, precision, recall, F1-score, classification report, and confusion matrix.

---

## Running the Applications

### Desktop application (Tkinter)

- Draw on canvas, upload image, or use webcam.
- Displays predicted digit and confidence; logs to SQLite.

```bash
python -m src.desktop_app
```

### Web application (Flask backend + frontend)

- **Backend:** `app.py` (Flask).
- **Frontend:** Single-page UI with draw canvas and file upload; calls `/api/predict` and shows result + recent history.

```bash
python app.py
```

Then open: **http://127.0.0.1:5000**

---

## API (Backend)

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Serves the web UI. |
| GET | `/api/health` | Returns `{ "model_loaded": true/false, "message": "..." }`. |
| POST | `/api/predict` | Predict digit. Body: multipart `image` **or** JSON `{ "image_base64": "data:image/...;base64,..." }`. Response: `{ "digit", "confidence", "probabilities" }`. |
| GET | `/api/recent?limit=50` | Returns recent prediction logs from the database. |

---

## Frontend (Web)

- **Draw:** Canvas 280×280 (white on black). Buttons: **Clear**, **Predict** (sends canvas as base64 to `/api/predict`).
- **Upload:** “Choose file & predict” sends the file as multipart or base64 to `/api/predict`.
- **Prediction:** Shows digit, confidence %, and a small confidence bar.
- **Recent predictions:** Table of timestamp, source, digit, confidence from `/api/recent`.
- **Health:** Indicator showing whether the model is loaded (from `/api/health`).

---

## Database (SQLite)

- **Path:** `artifacts/digit_recognition.db`
- **Table:** `predictions` — id, timestamp, source (e.g. `canvas`, `upload`, `web`, `webcam`), predicted_digit, confidence, probabilities (JSON), true_label, notes.

---

## Hardware Requirements

- **CPU:** Modern processor (e.g. Intel i5 / AMD Ryzen 5 or above).
- **RAM:** At least 4 GB.
- **GPU:** Optional (speeds up training).
- **Storage:** Few hundred MB (MNIST is small).

---

## Datasets

- **MNIST:** Used by default (`src/data_loader.load_mnist()`).
- **USPS (Kaggle):** Use `load_usps_csv(path)` in `src/data_loader.py` with your CSV path.
- **Handwritten Kanji (Kaggle):** Use `load_kanji_folder(root)` with your extracted folder structure.

---

## Pretrained / transfer learning

- **CNN:** Default; 28×28 grayscale input.
- **ResNet50 / VGG16:** Defined in `src/models.py` (`build_resnet_transfer`, `build_vgg16_transfer`). Input must be 224×224×3; add a training script that resizes/duplicates channels and uses these builders if you want to use them.

---

## Summary

- **Backend:** Flask in `app.py`; core logic in `src/` (data, preprocessing, models, training, evaluation, DB, inference).
- **Frontend:** `templates/index.html`, `static/css/style.css`, `static/js/app.js` (draw + upload, prediction display, history).
- **Desktop:** `src/desktop_app.py` for full offline use with webcam.
- **README:** This file describes the whole project and how to run frontend and backend together.

To get a complete flow: install deps → run `python -m src.train` → run `python app.py` → open http://127.0.0.1:5000 and draw or upload a digit.
