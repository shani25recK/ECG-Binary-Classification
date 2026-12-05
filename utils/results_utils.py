"""Read / write the artefacts produced by training and evaluation."""
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402

NOT_TRAINED_MESSAGE = "MODEL NOT TRAINED YET"


def read_json(path):
    """Return parsed JSON or None if the file is missing / unreadable."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def build_class_labels(class_names):
    """
    class_names = [negative, positive]. The saved mapping is the single source of
    truth used again at prediction time (output neuron = P(positive class)).
    """
    negative, positive = class_names
    return {
        "class_names": [negative, positive],
        "class_indices": {negative: 0, positive: 1},
        "positive_class": positive,
        "negative_class": negative,
        "threshold": config.CLASSIFICATION_THRESHOLD,
        "image_size": list(config.IMG_SIZE),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }


def load_class_labels():
    labels = read_json(config.CLASS_LABELS_PATH)
    if not labels or len(labels.get("class_names", [])) != config.REQUIRED_NUM_CLASSES:
        return None
    return labels


def load_evaluation():
    return read_json(config.EVALUATION_JSON_PATH)


def load_history():
    return read_json(config.HISTORY_JSON_PATH)


def summarize_history(history_doc):
    """Final-epoch and best-epoch numbers taken from the saved training history."""
    if not history_doc or not history_doc.get("history"):
        return None
    h = history_doc["history"]
    if not h.get("loss"):
        return None
    last = len(h["loss"]) - 1
    best = history_doc.get("best_epoch")
    best_idx = (best - 1) if best else last

    def pick(key, idx):
        values = h.get(key)
        return values[idx] if values and idx < len(values) else None

    return {
        "epochs_run": last + 1,
        "best_epoch": best_idx + 1,
        "final": {k: pick(k, last) for k in ("accuracy", "val_accuracy", "loss", "val_loss")},
        "best": {k: pick(k, best_idx) for k in ("accuracy", "val_accuracy", "loss", "val_loss")},
        "trained_at": history_doc.get("trained_at"),
        "duration_seconds": history_doc.get("duration_seconds"),
        "train_images": history_doc.get("train_images"),
        "val_images": history_doc.get("val_images"),
    }


def model_state():
    """
    Overall state of the trained model:

      status: 'not_trained' | 'trained' | 'evaluated'
      label : text for the UI ('MODEL NOT TRAINED YET' when nothing is trained)
    """
    model_exists = config.MODEL_PATH.is_file()
    labels = load_class_labels()
    evaluation = load_evaluation()
    if model_exists and labels:
        status = "evaluated" if evaluation else "trained"
    else:
        status = "not_trained"
    label = {
        "not_trained": NOT_TRAINED_MESSAGE,
        "trained": "Trained - not evaluated yet",
        "evaluated": "Trained and evaluated",
    }[status]
    return {
        "status": status,
        "label": label,
        "model_exists": model_exists,
        "labels_exist": labels is not None,
        "labels": labels,
        "tensorflow_installed": importlib.util.find_spec("tensorflow") is not None,
        "accuracy": evaluation.get("test_accuracy") if evaluation and status == "evaluated" else None,
    }


GRAPH_DEFINITIONS = (
    ("accuracy", "Training vs Validation Accuracy", config.ACCURACY_GRAPH_PATH),
    ("loss", "Training vs Validation Loss", config.LOSS_GRAPH_PATH),
    ("confusion", "Confusion Matrix", config.CONFUSION_MATRIX_PATH),
    ("distribution", "Class Distribution", config.CLASS_DISTRIBUTION_GRAPH_PATH),
)


def graph_info():
    """Describe each expected graph: key, title, path relative to results/, exists, mtime."""
    info = {}
    for key, title, path in GRAPH_DEFINITIONS:
        exists = path.is_file()
        info[key] = {
            "key": key,
            "title": title,
            "rel": path.relative_to(config.RESULTS_DIR).as_posix(),
            "exists": exists,
            "mtime": int(path.stat().st_mtime) if exists else 0,
        }
    return info
