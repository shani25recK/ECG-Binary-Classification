"""
Evaluate the trained model on dataset/test and save real metrics + graphs.

    python -m training.evaluate

Positive class = the class the single sigmoid neuron predicts (config.POSITIVE_CLASS_NAME,
usually 'Abnormal'). Precision / recall / F1 are reported for BOTH classes.
All numbers come from the model's predictions on the test images.
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             log_loss, precision_recall_fscore_support, roc_auc_score)

import config  # noqa: E402
from utils import dataset_utils, results_utils  # noqa: E402


def compute_metrics(y_true, probs, class_names, threshold=None):
    """
    Pure metric computation (no TensorFlow needed).

    y_true      : 0/1 labels, 0 = class_names[0] (negative), 1 = class_names[1] (positive)
    probs       : predicted P(positive class) per sample
    """
    threshold = config.CLASSIFICATION_THRESHOLD if threshold is None else threshold
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=float).reshape(-1)
    y_pred = (probs >= threshold).astype(int)
    labels = [0, 1]
    negative, positive = class_names

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    report_dict = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                        output_dict=True, zero_division=0)
    report_text = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                        digits=4, zero_division=0)

    roc_auc = None
    if len(set(y_true.tolist())) == 2:
        roc_auc = float(roc_auc_score(y_true, probs))

    def group(key):
        row = report_dict[key]
        return {"precision": float(row["precision"]), "recall": float(row["recall"]),
                "f1": float(row["f1-score"]), "support": int(row["support"])}

    return {
        "class_names": list(class_names),
        "positive_class": positive,
        "negative_class": negative,
        "threshold": float(threshold),
        "num_test_images": int(len(y_true)),
        "test_class_counts": {negative: int((y_true == 0).sum()), positive: int((y_true == 1).sum())},
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_loss": float(log_loss(y_true, np.clip(probs, 1e-7, 1 - 1e-7), labels=labels)),
        "roc_auc": roc_auc,
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]),
                   "f1": float(f1[i]), "support": int(support[i])}
            for i, name in enumerate(class_names)
        },
        "macro_avg": group("macro avg"),
        "weighted_avg": group("weighted avg"),
        "positive_class_metrics": {"precision": float(precision[1]), "recall": float(recall[1]),
                                   "f1": float(f1[1])},
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_cells": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "classification_report_text": report_text,
    }


def run_evaluation():
    """Load the saved model, predict on dataset/test, write metrics, report and graphs."""
    config.ensure_directories()
    if not config.MODEL_PATH.is_file():
        raise SystemExit("MODEL NOT TRAINED YET. Train first: python -m training.train")
    labels = results_utils.load_class_labels()
    if labels is None:
        raise SystemExit("models/class_labels.json is missing. Retrain: python -m training.train")

    report = dataset_utils.validate_dataset(require_test=True)
    if not report["valid"]:
        dataset_utils.print_report(report)
        raise SystemExit("Evaluation needs a valid dataset (including the test folder).")

    class_names = labels["class_names"]
    if sorted(report["class_names"], key=str.lower) != sorted(class_names, key=str.lower):
        raise SystemExit(
            f"Dataset classes {report['class_names']} differ from the model's classes {class_names}. "
            "Retrain the model for this dataset."
        )

    from tensorflow import keras

    from training.data_generator import ECGSequence
    from utils.plotting import plot_class_distribution, plot_confusion_matrix, plot_history

    test_paths, test_labels = dataset_utils.collect_samples(config.TEST_DIR, class_names)
    print(f"Evaluating on {len(test_paths)} test images ...")
    model = keras.models.load_model(str(config.MODEL_PATH), compile=False)
    probs = model.predict(ECGSequence(test_paths, test_labels, shuffle=False), verbose=1).reshape(-1)

    results = compute_metrics(test_labels, probs, class_names, labels.get("threshold"))
    results["evaluated_at"] = datetime.now().isoformat(timespec="seconds")
    results["model_file"] = config.display_path(config.MODEL_PATH)

    results_utils.save_json(config.EVALUATION_JSON_PATH, results)
    config.CLASSIFICATION_REPORT_PATH.write_text(
        f"Positive class: {results['positive_class']} | threshold: {results['threshold']}\n\n"
        f"{results['classification_report_text']}\n"
        f"Test accuracy: {results['test_accuracy']:.4f}\n",
        encoding="utf-8",
    )

    import pandas as pd

    pd.DataFrame({
        "file": [config.display_path(p) for p in test_paths],
        "true_class": [class_names[i] for i in test_labels],
        f"p_{results['positive_class']}": probs,
        "predicted_class": [class_names[int(p >= results["threshold"])] for p in probs],
    }).to_csv(config.TEST_PREDICTIONS_CSV_PATH, index=False)

    plot_confusion_matrix(results["confusion_matrix"], class_names, positive_class=results["positive_class"])
    plot_class_distribution(report["train_counts"], report["test_counts"])
    history_doc = results_utils.load_history()
    if history_doc and history_doc.get("history"):
        plot_history(history_doc["history"])

    print("\n" + "=" * 64)
    print(f"Positive class : {results['positive_class']}")
    print(f"Test accuracy  : {results['test_accuracy']:.4f}")
    print(f"Test loss      : {results['test_loss']:.4f}")
    print("\n" + results["classification_report_text"])
    print(f"Confusion matrix (rows = true, cols = predicted; order = {class_names}):")
    print(np.array(results["confusion_matrix"]))
    print(f"\nSaved to {config.display_path(config.REPORTS_DIR)} and {config.display_path(config.GRAPHS_DIR)}")
    return results


if __name__ == "__main__":
    run_evaluation()
