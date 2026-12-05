"""Matplotlib / Seaborn charts saved to the results/ folder (headless backend)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

import config  # noqa: E402

NAVY, BLUE, LIGHT_BLUE, GRID, RED = "#0B1F3A", "#2F9BFF", "#9FD0FF", "#E3EAF3", "#E5484D"


def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, fontsize=14, fontweight="bold", color=NAVY, pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, color=NAVY)
    if ylabel:
        ax.set_ylabel(ylabel, color=NAVY)
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#C9D6E6")


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def _curve(history, train_key, val_key, title, ylabel, out_path, best="min"):
    if train_key not in history or val_key not in history:
        return None
    epochs = np.arange(1, len(history[train_key]) + 1)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(epochs, history[train_key], color=BLUE, linewidth=2.4, marker="o", markersize=4, label="Training")
    ax.plot(epochs, history[val_key], color=NAVY, linewidth=2.4, marker="s", markersize=4, label="Validation")
    values = np.asarray(history[val_key])
    best_idx = int(values.argmin() if best == "min" else values.argmax())
    ax.scatter([epochs[best_idx]], [values[best_idx]], s=120, color=RED, zorder=5,
               label=f"Best validation (epoch {epochs[best_idx]})")
    _style(ax, title, "Epoch", ylabel)
    ax.legend(frameon=False)
    return _save(fig, out_path)


def plot_history(history, accuracy_path=None, loss_path=None):
    """Training vs validation accuracy and loss. `history` = dict of per-epoch lists."""
    accuracy = _curve(history, "accuracy", "val_accuracy", "Training vs Validation Accuracy",
                      "Accuracy", accuracy_path or config.ACCURACY_GRAPH_PATH, best="max")
    loss = _curve(history, "loss", "val_loss", "Training vs Validation Loss",
                  "Binary cross-entropy loss", loss_path or config.LOSS_GRAPH_PATH, best="min")
    return accuracy, loss


def plot_confusion_matrix(cm, class_names, out_path=None, positive_class=None):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, square=True, linewidths=1,
                linecolor="white", annot_kws={"size": 18, "weight": "bold"},
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title("Confusion Matrix (test set)", fontsize=14, fontweight="bold", color=NAVY, pad=12)
    ax.set_xlabel("Predicted label", color=NAVY)
    ax.set_ylabel("True label", color=NAVY)
    if positive_class:
        fig.text(0.5, 0.01, f"Positive class: {positive_class}", ha="center", fontsize=9, color="#6B7A90")
    return _save(fig, out_path or config.CONFUSION_MATRIX_PATH)


def plot_class_distribution(train_counts, test_counts, out_path=None):
    names = sorted(set(train_counts) | set(test_counts), key=str.lower)
    train = [train_counts.get(n, 0) for n in names]
    test = [test_counts.get(n, 0) for n in names]
    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bars = [ax.bar(x - width / 2, train, width, color=BLUE, label="Train"),
            ax.bar(x + width / 2, test, width, color=LIGHT_BLUE, label="Test")]
    for group in bars:
        for rect in group:
            ax.annotate(f"{int(rect.get_height())}", (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                        ha="center", va="bottom", fontsize=10, color=NAVY, xytext=(0, 3),
                        textcoords="offset points")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    _style(ax, "Class Distribution", None, "Number of images")
    ax.grid(False, axis="x")
    ax.legend(frameon=False)
    return _save(fig, out_path or config.CLASS_DISTRIBUTION_GRAPH_PATH)
