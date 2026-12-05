"""
Train the CNN on the dataset in dataset/train.

    python -m training.train
    python -m training.train --epochs 5 --batch-size 16
    python -m training.train --no-eval          # skip the evaluation step

Training refuses to start unless the dataset is valid (exactly two classes in
train/ and test/). The test folder is NOT touched during training: the
validation set is a stratified split of train/.
"""
import argparse
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from utils import dataset_utils, results_utils  # noqa: E402


def _parse_args(argv):
    parser = argparse.ArgumentParser(description="Train the ECG binary CNN classifier.")
    parser.add_argument("--epochs", type=int, default=None, help=f"max epochs (default {config.EPOCHS})")
    parser.add_argument("--batch-size", type=int, default=None, help=f"batch size (default {config.BATCH_SIZE})")
    parser.add_argument("--no-eval", action="store_true", help="do not run evaluation after training")
    return parser.parse_args(argv)


def _fail(message):
    print(f"\n[STOPPED] {message}")
    return 1


def main(argv=None):
    args = _parse_args(argv)
    config.ensure_directories()

    # ---- 1. Dataset validation (no training without a valid dataset) --------------------
    report = dataset_utils.validate_dataset(require_test=True)
    dataset_utils.print_report(report)
    if not report["valid"]:
        return _fail("Training did not start because the dataset is not valid.")

    try:
        import numpy as np
        import tensorflow as tf
        from tensorflow import keras
        from sklearn.model_selection import train_test_split
        from sklearn.utils.class_weight import compute_class_weight
        import pandas as pd
    except ImportError as exc:
        return _fail(f"A required package is missing ({exc}). Run: pip install -r requirements.txt")

    from training.data_generator import ECGSequence
    from training.model import build_cnn, compile_model
    from utils.plotting import plot_class_distribution, plot_history

    keras.utils.set_random_seed(config.SEED)
    epochs = args.epochs or config.EPOCHS
    batch_size = args.batch_size or config.BATCH_SIZE

    # ---- 2. Class order / label mapping ------------------------------------------------
    class_names = dataset_utils.resolve_class_order(report["class_names"])  # [negative, positive]
    print(f"\nLabel mapping: 0 = {class_names[0]} | 1 = {class_names[1]} (positive class, sigmoid output)")

    train_paths, train_labels = dataset_utils.collect_samples(config.TRAIN_DIR, class_names)
    test_paths, _ = dataset_utils.collect_samples(config.TEST_DIR, class_names)

    # ---- 3. Integrity checks -----------------------------------------------------------
    if config.VERIFY_DATASET_IMAGES:
        print("\nVerifying that every image can be decoded ...")
        bad = dataset_utils.find_unreadable_images(train_paths + test_paths)
        if bad:
            for path, reason in bad[:10]:
                print(f"  unreadable: {config.display_path(path)} -> {reason}")
            return _fail(f"{len(bad)}+ unreadable image(s) found. Remove or replace them and run again.")

    if config.CHECK_DUPLICATE_LEAKAGE:
        print("Checking for identical images shared between train and test (data leakage) ...")
        dupes = dataset_utils.find_duplicate_files({"train": train_paths, "test": test_paths})
        if dupes["cross_split"]:
            print(f"[WARNING] {len(dupes['cross_split'])} image(s) appear in BOTH train and test. "
                  "Test results will be optimistic. Examples:")
            for group in dupes["cross_split"][:5]:
                print("   - " + " == ".join(config.display_path(p) for _, p in group))
        if dupes["within_split"]:
            print(f"[WARNING] {len(dupes['within_split'])} duplicate group(s) inside train/ "
                  "(the same image may land in both the training and validation split).")

    # ---- 4. Stratified train / validation split (test set stays untouched) ---------------
    tr_paths, val_paths, tr_labels, val_labels = train_test_split(
        train_paths, train_labels, test_size=config.VALIDATION_SPLIT,
        stratify=train_labels, random_state=config.SEED,
    )
    print(f"\nTraining images: {len(tr_paths)} | Validation images: {len(val_paths)} | "
          f"Test images (held out): {len(test_paths)}")

    train_seq = ECGSequence(tr_paths, tr_labels, batch_size=batch_size, shuffle=True)
    val_seq = ECGSequence(val_paths, val_labels, batch_size=batch_size, shuffle=False)

    class_weight = None
    if config.USE_CLASS_WEIGHTS:
        weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=np.array(tr_labels))
        class_weight = {0: float(weights[0]), 1: float(weights[1])}
        print(f"Class weights: {class_weight}")

    # ---- 5. Model ----------------------------------------------------------------------
    model = compile_model(build_cnn())
    model.summary()

    if config.CHECKPOINT_PATH.exists():
        config.CHECKPOINT_PATH.unlink()  # never reuse a checkpoint from an earlier run
    callbacks = [
        keras.callbacks.EarlyStopping(monitor=config.MONITOR_METRIC, patience=config.EARLY_STOPPING_PATIENCE,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(filepath=str(config.CHECKPOINT_PATH), monitor=config.MONITOR_METRIC,
                                        save_best_only=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor=config.MONITOR_METRIC, factor=config.REDUCE_LR_FACTOR,
                                          patience=config.REDUCE_LR_PATIENCE, min_lr=config.MIN_LEARNING_RATE,
                                          verbose=1),
    ]

    # ---- 6. Training -------------------------------------------------------------------
    print(f"\nStarting training (max {epochs} epochs) ...\n")
    started = time.time()
    history = model.fit(train_seq, validation_data=val_seq, epochs=epochs,
                        class_weight=class_weight, callbacks=callbacks, verbose=1)
    duration = time.time() - started

    if not config.CHECKPOINT_PATH.is_file():
        return _fail("No checkpoint was written, so no model was saved.")

    # ---- 7. Save model, labels, history -------------------------------------------------
    shutil.copy2(config.CHECKPOINT_PATH, config.MODEL_PATH)  # best epoch by validation loss
    results_utils.save_json(config.CLASS_LABELS_PATH, results_utils.build_class_labels(class_names))

    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    best_epoch = int(np.argmin(hist["val_loss"])) + 1
    results_utils.save_json(config.HISTORY_JSON_PATH, {
        "history": hist,
        "epochs_run": len(hist["loss"]),
        "best_epoch": best_epoch,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "duration_seconds": round(duration, 1),
        "train_images": len(tr_paths),
        "val_images": len(val_paths),
        "class_names": class_names,
        "class_weight": class_weight,
        "hyperparameters": config.training_summary(),
        "tensorflow_version": tf.__version__,
    })
    pd.DataFrame(hist).assign(epoch=lambda d: d.index + 1).to_csv(config.HISTORY_CSV_PATH, index=False)

    plot_history(hist)
    plot_class_distribution(report["train_counts"], report["test_counts"])

    # Metrics of an older model would be misleading for this new one.
    for stale in (config.EVALUATION_JSON_PATH, config.CLASSIFICATION_REPORT_PATH,
                  config.TEST_PREDICTIONS_CSV_PATH, config.CONFUSION_MATRIX_PATH):
        stale.unlink(missing_ok=True)

    print(f"\nTraining finished in {duration / 60:.1f} min. Best epoch: {best_epoch}.")
    print(f"Model saved to          : {config.display_path(config.MODEL_PATH)}")
    print(f"Class labels saved to   : {config.display_path(config.CLASS_LABELS_PATH)}")
    print(f"Training history saved  : {config.display_path(config.HISTORY_JSON_PATH)}")

    # ---- 8. Evaluation on the untouched test set ----------------------------------------
    if args.no_eval:
        print("\nEvaluation skipped. Run it with:  python -m training.evaluate")
        return 0
    from training.evaluate import run_evaluation

    run_evaluation()
    return 0


if __name__ == "__main__":
    sys.exit(main())
