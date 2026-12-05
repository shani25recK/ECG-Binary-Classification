"""
Prediction with the trained CNN.

TensorFlow is imported lazily so the web application (dashboard, dataset and
about pages) still starts when TensorFlow is missing or no model exists yet.
"""
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from preprocessing.image_preprocessing import preprocess_for_model  # noqa: E402
from utils.results_utils import NOT_TRAINED_MESSAGE, load_class_labels  # noqa: E402


class ModelNotAvailableError(RuntimeError):
    """The trained model, its class labels or TensorFlow is not available."""


_lock = threading.Lock()
_cache = {"model": None, "labels": None, "mtime": None}


def _load_model():
    """Load (and cache) the model; reload automatically if the file changed."""
    if not config.MODEL_PATH.is_file():
        raise ModelNotAvailableError(
            f"{NOT_TRAINED_MESSAGE}. Add the dataset and run: python -m training.train"
        )
    labels = load_class_labels()
    if labels is None:
        raise ModelNotAvailableError(
            f"Class labels file '{config.display_path(config.CLASS_LABELS_PATH)}' is missing or invalid. "
            "Retrain the model: python -m training.train"
        )
    mtime = config.MODEL_PATH.stat().st_mtime
    if _cache["model"] is not None and _cache["mtime"] == mtime:
        _cache["labels"] = labels
        return _cache["model"], labels

    try:
        from tensorflow import keras
    except ImportError as exc:
        raise ModelNotAvailableError(
            "TensorFlow is not installed in this environment. Run: pip install -r requirements.txt"
        ) from exc

    try:
        model = keras.models.load_model(str(config.MODEL_PATH), compile=False)
    except Exception as exc:
        raise ModelNotAvailableError(f"The saved model could not be loaded: {exc}") from exc

    if model.output_shape[-1] != 1:
        raise ModelNotAvailableError("The saved model does not have a single sigmoid output neuron.")
    _cache.update(model=model, labels=labels, mtime=mtime)
    return model, labels


def predict_image(rgb_image):
    """
    Classify one RGB uint8 image (H, W, 3).

    The model output is P(positive class). The class-to-output mapping comes from
    models/class_labels.json, which was written during training.
    """
    with _lock:
        model, labels = _load_model()
        batch = preprocess_for_model(rgb_image)
        p_positive = float(model.predict(batch, verbose=0).reshape(-1)[0])

    negative, positive = labels["negative_class"], labels["positive_class"]
    threshold = float(labels.get("threshold", config.CLASSIFICATION_THRESHOLD))
    p_positive = min(max(p_positive, 0.0), 1.0)
    probabilities = {negative: 1.0 - p_positive, positive: p_positive}

    is_positive = p_positive >= threshold
    predicted = positive if is_positive else negative
    return {
        "predicted_class": predicted,
        "is_positive_class": is_positive,
        "confidence": round(probabilities[predicted] * 100, 2),
        "probabilities": [
            {"class": negative, "probability": round(probabilities[negative] * 100, 2)},
            {"class": positive, "probability": round(probabilities[positive] * 100, 2)},
        ],
        "positive_class": positive,
        "threshold": threshold,
    }
