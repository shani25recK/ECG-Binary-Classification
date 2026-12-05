# ECG Image Classification using CNN — Binary Classification (Normal vs Abnormal)

A complete academic project: a **Flask** web application and a **custom CNN (TensorFlow/Keras)** that classify
ECG images into **Normal** or **Abnormal**.

> **Disclaimer:** This is an academic research prototype. It is **not** a clinically validated diagnostic
> system. Predictions must **not** be used for medical diagnosis or treatment decisions.

## 1. Features

- Custom CNN: Conv → BatchNorm → ReLU blocks, MaxPooling, Dropout, Global Average Pooling, Dense head,
  **one sigmoid output neuron**, **binary cross-entropy**, **Adam**.
- Automatic class-folder detection and validation (exactly 2 classes; informative errors; training refuses to
  start on an invalid dataset).
- Stratified train/validation split, augmentation on training data only, held-out test set,
  detection of identical images shared between train and test (data leakage).
- Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau.
- Saved: model (`.keras`), class labels, training history (JSON + CSV), evaluation results, graphs.
- Metrics: accuracy, loss, precision / recall / F1 for **both** classes, confusion matrix, classification report,
  ROC AUC. Positive class is defined explicitly (default: `Abnormal`).
- Web GUI: dark-navy sidebar, white background, light-blue accents, 5 pages, drag-and-drop upload with preview.

## 2. Project structure

```
ECG_Binary_Classification/
├── app.py                      Flask application (routes)
├── config.py                   All paths and training settings
├── requirements.txt
├── README.md
├── dataset/
│   ├── train/{Normal,Abnormal}/   <- you add images here
│   └── test/{Normal,Abnormal}/
├── models/                     ecg_cnn_model.keras, class_labels.json (created by training)
├── training/
│   ├── model.py                CNN architecture
│   ├── data_generator.py       Batch loader (streams from disk)
│   ├── train.py                Training pipeline
│   └── evaluate.py             Test-set evaluation
├── preprocessing/
│   └── image_preprocessing.py  RGB, 224x224, normalisation (shared by training + web app)
├── utils/
│   ├── dataset_utils.py        Dataset detection / validation / counts
│   ├── prediction.py           Model loading + prediction
│   ├── results_utils.py        Reads training / evaluation artefacts
│   └── plotting.py             Matplotlib / Seaborn graphs
├── templates/                  base, index, predict, performance, dataset, about, error
├── static/{css,js,images,uploads}/
├── results/{graphs,confusion_matrix,reports}/
├── tests/test_project.py       Tests that run without TensorFlow or a dataset
└── .vscode/                    VS Code launch + settings
```

## 3. Windows setup (PowerShell, VS Code)

**Prerequisites:** Windows 10/11, [Python 3.10, 3.11 or 3.12](https://www.python.org/downloads/) (tick *Add Python to PATH*
during installation), [VS Code](https://code.visualstudio.com/) with the *Python* extension. TensorFlow on native Windows
runs on the **CPU** (training is slower than on a GPU but works fine for a college project).

### Step 1 — Open the project in VS Code

Unzip the project, then in VS Code choose **File → Open Folder…** and select `ECG_Binary_Classification`.
Open the integrated terminal with **Ctrl + `** (make sure it is **PowerShell**).

```powershell
cd path\to\ECG_Binary_Classification
```

### Step 2 — Create a virtual environment

```powershell
python -m venv venv
```

### Step 3 — Activate the environment

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks the script ("running scripts is disabled"), allow it for this terminal session only and retry:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

Your prompt now starts with `(venv)`. In VS Code press **Ctrl+Shift+P → Python: Select Interpreter** and pick
`.\venv\Scripts\python.exe`.

### Step 4 — Install requirements

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5 — Run the Flask application (works before the dataset exists)

```powershell
python app.py
```

Open <http://127.0.0.1:5000>. All five pages work; the dashboard, performance and prediction pages tell you that
the dataset / model is not available yet. Stop the server with **Ctrl + C**.

### Step 6 — Add the dataset (later)

Copy your images into this structure (class folder names are detected automatically; use the **same two names in
`train` and `test`**):

```
dataset\
├── train\
│   ├── Normal\
│   └── Abnormal\
└── test\
    ├── Normal\
    └── Abnormal\
```

```powershell
Copy-Item -Recurse "D:\MyECGData\train\*" .\dataset\train\
Copy-Item -Recurse "D:\MyECGData\test\*"  .\dataset\test\
```

Keep the dataset somewhere else? Point the project at it (current terminal session only):

```powershell
$env:ECG_DATASET_DIR = "D:\ECG\dataset"
```

Validate it and print the class-wise distribution (also saves `results\graphs\class_distribution.png`):

```powershell
python -m utils.dataset_utils
```

### Step 7 — Train the CNN

```powershell
python -m training.train
```

Useful options: `--epochs 5` (quick trial), `--batch-size 16` (less memory), `--no-eval` (skip evaluation).
Training stops with a clear message if the dataset is invalid. When finished it saves
`models\ecg_cnn_model.keras`, `models\class_labels.json`, `results\reports\training_history.json/.csv`
and the accuracy / loss graphs, then evaluates automatically.

### Step 8 — Evaluate the model (also runs at the end of training)

```powershell
python -m training.evaluate
```

Writes `results\reports\evaluation_results.json`, `classification_report.txt`, `test_predictions.csv`,
`results\confusion_matrix\confusion_matrix.png` and the graphs in `results\graphs\`.

### Step 9 — Start the web application and test predictions

```powershell
python app.py
```

1. Open <http://127.0.0.1:5000/predict> (**ECG Classification** in the sidebar).
2. Drag & drop (or click to choose) a JPG / JPEG / PNG ECG image.
3. Press **Predict** → predicted class, confidence and both class probabilities appear.
4. Open **Model Performance** for the metrics, confusion matrix and graphs.

The model is loaded from disk, so retraining is not needed each time you launch the app.

### Run from VS Code instead of the terminal

`.vscode\launch.json` provides **Run and Debug (F5)** entries: *Run Flask App*, *Check Dataset*, *Train CNN*,
*Evaluate CNN*.

## 4. Configuration (`config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `DATASET_DIR` | `dataset/` (or env `ECG_DATASET_DIR`) | Dataset location |
| `POSITIVE_CLASS_NAME` | `Abnormal` | Class predicted by the sigmoid neuron |
| `IMG_HEIGHT/WIDTH` | 224 | Input size |
| `BATCH_SIZE`, `EPOCHS`, `LEARNING_RATE` | 32, 40, 1e-3 | Training |
| `VALIDATION_SPLIT` | 0.20 | Stratified split taken from `train/` |
| `CONV_FILTERS`, `DENSE_UNITS`, dropout values | see file | Architecture |
| `AUGMENTATION_ENABLED` and `AUG_*` | on | Augmentation (training only, no flips) |
| `EARLY_STOPPING_PATIENCE`, `REDUCE_LR_*` | 8, 3 | Callbacks |
| `USE_CLASS_WEIGHTS` | True | Handles class imbalance |
| `CLASSIFICATION_THRESHOLD` | 0.5 | P(positive) ≥ threshold → positive class |
| `SAVE_UPLOADS` | False | Keep uploaded images in `static/uploads/` (env `ECG_SAVE_UPLOADS=1`) |

## 5. How the important parts work

- **Class ↔ output mapping.** Class order is `[negative, positive]` (default `[Normal, Abnormal]`). Label 0 = negative,
  label 1 = positive; the single sigmoid output is *P(positive)*. The mapping is stored in
  `models/class_labels.json` and the web app reads it back, so predictions are always labelled consistently.
- **Positive class.** `Abnormal` by default (if no folder matches, the alphabetically second class). Metrics headlined
  on the Performance page refer to this class; both classes appear in the class-wise table.
- **No data leakage.** `test/` is never used in training or for callbacks. Validation is a stratified split of `train/`.
  Byte-identical images shared between `train/` and `test/` are reported before training.
- **Same preprocessing everywhere.** `preprocessing/image_preprocessing.py` is used for training, evaluation and upload
  prediction (RGB, 224×224, ÷255). Uploaded files are validated by extension *and* by file signature / decodability.
- **Checkpointing.** The best epoch (lowest validation loss) is saved as the final model.
- **Stale results.** After retraining, old evaluation files are deleted so metrics never belong to a different model.

## 6. Web pages and routes

| Page | Route |
|---|---|
| Home Dashboard | `/` |
| ECG Image Classification | `/predict` (GET page, POST JSON API) |
| Model Performance | `/performance` |
| Dataset Information | `/dataset` |
| About Project | `/about` |

Bootstrap, Bootstrap Icons, Chart.js and the Inter font are loaded from CDNs, so an internet connection is needed for
the full styling (the app logic itself works offline).

## 7. Tests

```powershell
python -m unittest discover -s tests -v
```

These cover dataset validation, preprocessing, metric calculation, all page routes and upload validation. They run
without TensorFlow and without a dataset (they use tiny temporary images outside `dataset/`).
The CNN training itself needs your dataset and TensorFlow.

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| `No matching distribution found for tensorflow` | Use Python 3.10–3.12 (64-bit) and upgrade pip |
| Training stops: "dataset is not valid" | Run `python -m utils.dataset_utils` and read the listed errors |
| Out-of-memory during training | `python -m training.train --batch-size 8` |
| Training very slow | Normal on CPU; try `--epochs 5` first or reduce `CONV_FILTERS` in `config.py` |
| Page says `MODEL NOT TRAINED YET` | Train first (Step 7); reload the page |
| "TensorFlow is not installed" on predict page | Activate the venv and run `pip install -r requirements.txt` |
| Port 5000 busy | `$env:PORT = "5001"; python app.py` |
| Unstyled pages | CDN assets could not load; check the internet connection |

## 9. Limitations

- Not clinically validated; for academic use only.
- Quality depends entirely on your dataset (size, balance, source, label quality).
- The model does not check that an uploaded image is actually an ECG: any image receives a prediction.
- A binary label cannot describe specific cardiac conditions, and the model gives no explanation.

## 10. Development phases (as implemented)

1. Project architecture and folders → 2. Frontend GUI (`templates/`, `static/`) → 3. Flask backend (`app.py`)
→ 4. CNN architecture (`training/model.py`) → 5. Dataset integration & validation (`utils/dataset_utils.py`)
→ 6. Training & evaluation (`training/train.py`, `evaluate.py`) → 7. Prediction (`utils/prediction.py`)
→ 8. Performance dashboard (`performance.html`) → 9. Tests & documentation (`tests/`, this README).
