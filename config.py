"""
Central configuration for the ECG Binary Classification project.

Every path is built relative to this file, so the project works on Windows,
macOS and Linux no matter where the folder is placed.

Most values can be edited here. A few can also be overridden with
environment variables (useful when the dataset lives outside the project):

    PowerShell:  $env:ECG_DATASET_DIR = "D:\\ECG\\dataset"
"""
import os
import secrets
from pathlib import Path

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent


def _env_path(name, default):
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


def _env_bool(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def display_path(path):
    """Return a short, relative, forward-slash path for messages and the UI."""
    try:
        return Path(path).resolve().relative_to(BASE_DIR).as_posix()
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------
# Dataset (added manually later)
# --------------------------------------------------------------------------
DATASET_DIR = _env_path("ECG_DATASET_DIR", BASE_DIR / "dataset")
TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"

# Image types that are counted / used when training.
DATASET_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
# Image types accepted through the web upload form.
ALLOWED_UPLOAD_EXTENSIONS = {"jpg", "jpeg", "png"}

REQUIRED_NUM_CLASSES = 2          # binary classification: exactly two classes
# Class that is treated as the "positive" class. The single sigmoid output
# neuron is P(positive class). If no class folder matches this name
# (case-insensitive) the alphabetically second class becomes positive.
POSITIVE_CLASS_NAME = "Abnormal"
MIN_IMAGES_PER_CLASS = 10         # minimum training images per class
VERIFY_DATASET_IMAGES = True      # check every image can be decoded before training
CHECK_DUPLICATE_LEAKAGE = True    # hash files to detect identical images across splits

# --------------------------------------------------------------------------
# Image preprocessing
# --------------------------------------------------------------------------
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3                  # RGB
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)
MIN_UPLOAD_IMAGE_SIDE = 32        # reject uploads smaller than this (pixels)

# --------------------------------------------------------------------------
# CNN / training hyper-parameters
# --------------------------------------------------------------------------
SEED = 42
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 1e-3
VALIDATION_SPLIT = 0.20           # stratified split taken from the train folder
CLASSIFICATION_THRESHOLD = 0.5    # P(positive) >= threshold -> positive class
USE_CLASS_WEIGHTS = True          # compensate for class imbalance

CONV_FILTERS = (32, 64, 128, 256)  # one conv block per entry
CONV_DROPOUT = 0.25
DENSE_UNITS = 128
DENSE_DROPOUT = 0.5

# Data augmentation (training data only; ECG images are NOT flipped)
AUGMENTATION_ENABLED = False
AUG_ROTATION = 0.03               # fraction of a full turn (~ +/-11 degrees)
AUG_TRANSLATION = 0.05
AUG_ZOOM = 0.10
AUG_CONTRAST = 0.10

# Callbacks
MONITOR_METRIC = "val_loss"
EARLY_STOPPING_PATIENCE = 8
REDUCE_LR_PATIENCE = 3
REDUCE_LR_FACTOR = 0.5
MIN_LEARNING_RATE = 1e-6

# --------------------------------------------------------------------------
# Output locations
# --------------------------------------------------------------------------
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "ecg_cnn_model.keras"
CHECKPOINT_PATH = MODELS_DIR / "ecg_cnn_best_checkpoint.keras"
CLASS_LABELS_PATH = MODELS_DIR / "class_labels.json"

RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"
CONFUSION_MATRIX_DIR = RESULTS_DIR / "confusion_matrix"
REPORTS_DIR = RESULTS_DIR / "reports"

HISTORY_JSON_PATH = REPORTS_DIR / "training_history.json"
HISTORY_CSV_PATH = REPORTS_DIR / "training_history.csv"
EVALUATION_JSON_PATH = REPORTS_DIR / "evaluation_results.json"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.txt"
TEST_PREDICTIONS_CSV_PATH = REPORTS_DIR / "test_predictions.csv"

ACCURACY_GRAPH_PATH = GRAPHS_DIR / "training_vs_validation_accuracy.png"
LOSS_GRAPH_PATH = GRAPHS_DIR / "training_vs_validation_loss.png"
CLASS_DISTRIBUTION_GRAPH_PATH = GRAPHS_DIR / "class_distribution.png"
CONFUSION_MATRIX_PATH = CONFUSION_MATRIX_DIR / "confusion_matrix.png"

# --------------------------------------------------------------------------
# Flask web application
# --------------------------------------------------------------------------
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
MAX_UPLOAD_MB = 10
SAVE_UPLOADS = _env_bool("ECG_SAVE_UPLOADS", False)  # uploads are processed in memory by default
SECRET_KEY = os.environ.get("SECRET_KEY") or secrets.token_hex(16)
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "5000"))
DEBUG = _env_bool("FLASK_DEBUG", False)

PROJECT_TITLE = "ECG Image Classification using CNN"
PROJECT_SUBTITLE = "Binary classification of ECG images: Normal vs Abnormal"
DISCLAIMER = (
    "Academic research prototype. This application is not a clinically validated "
    "diagnostic system. Predictions must not be used for medical diagnosis or "
    "treatment decisions."
)


def ensure_directories():
    """Create the output folders that the application writes into."""
    for folder in (MODELS_DIR, GRAPHS_DIR, CONFUSION_MATRIX_DIR, REPORTS_DIR, UPLOAD_FOLDER):
        folder.mkdir(parents=True, exist_ok=True)


def training_summary():
    """Hyper-parameters as a plain dict (stored with the training history)."""
    return {
        "image_size": list(IMG_SIZE),
        "batch_size": BATCH_SIZE,
        "max_epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "validation_split": VALIDATION_SPLIT,
        "seed": SEED,
        "threshold": CLASSIFICATION_THRESHOLD,
        "conv_filters": list(CONV_FILTERS),
        "conv_dropout": CONV_DROPOUT,
        "dense_units": DENSE_UNITS,
        "dense_dropout": DENSE_DROPOUT,
        "augmentation": AUGMENTATION_ENABLED,
        "class_weights": USE_CLASS_WEIGHTS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "reduce_lr_patience": REDUCE_LR_PATIENCE,
        "reduce_lr_factor": REDUCE_LR_FACTOR,
        "monitor": MONITOR_METRIC,
    }
