"""
Dataset detection, counting and validation.

Run from the project root to check a dataset at any time:

    python -m utils.dataset_utils
"""
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402

EXPECTED_STRUCTURE = """dataset/
├── train/
│   ├── Normal/
│   └── Abnormal/
└── test/
    ├── Normal/
    └── Abnormal/"""


# --------------------------------------------------------------------------
# Scanning
# --------------------------------------------------------------------------
def _is_image(path):
    return path.is_file() and path.suffix.lower() in config.DATASET_IMAGE_EXTENSIONS


def list_class_folders(split_dir):
    """Sub-folders of a split directory (hidden / underscore folders are ignored)."""
    split_dir = Path(split_dir)
    if not split_dir.is_dir():
        return []
    return sorted(
        (d for d in split_dir.iterdir() if d.is_dir() and not d.name.startswith((".", "_"))),
        key=lambda d: d.name.lower(),
    )


def list_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if _is_image(p))


def count_images(folder):
    return sum(1 for p in Path(folder).rglob("*") if _is_image(p))


def scan_split(split_dir):
    """Return {'exists': bool, 'classes': {class_name: image_count}} for train/ or test/."""
    split_dir = Path(split_dir)
    return {
        "exists": split_dir.is_dir(),
        "classes": {d.name: count_images(d) for d in list_class_folders(split_dir)},
    }


def resolve_class_order(class_names):
    """
    Return [negative_class, positive_class].

    The index in this list is the label used for training, so
    index 0 = negative class and index 1 = positive class = the single
    sigmoid output neuron P(positive). The positive class is
    config.POSITIVE_CLASS_NAME if present, otherwise the alphabetically
    second class.
    """
    names = sorted(class_names, key=str.lower)
    if len(names) != config.REQUIRED_NUM_CLASSES:
        raise ValueError(f"Exactly {config.REQUIRED_NUM_CLASSES} classes are required, got {len(names)}.")
    positive = next((n for n in names if n.lower() == config.POSITIVE_CLASS_NAME.lower()), names[1])
    negative = next(n for n in names if n != positive)
    return [negative, positive]


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
def validate_dataset(require_test=True, min_images=None):
    """
    Check the dataset on disk. Never raises; returns a report dict:

        valid, errors[], warnings[], train_counts{}, test_counts{},
        class_names[neg, pos] (only when exactly two classes were found in train/),
        positive_class, negative_class, train_total, test_total
    """
    min_images = config.MIN_IMAGES_PER_CLASS if min_images is None else min_images
    errors, warnings = [], []
    train = scan_split(config.TRAIN_DIR)
    test = scan_split(config.TEST_DIR)
    train_names, test_names = list(train["classes"]), list(test["classes"])

    if not config.DATASET_DIR.is_dir():
        errors.append(
            f"Dataset folder '{config.display_path(config.DATASET_DIR)}' does not exist. "
            "Create it and add 'train' and 'test' sub-folders, each containing two class folders."
        )
    else:
        splits = (("train", train, config.TRAIN_DIR, True), ("test", test, config.TEST_DIR, require_test))
        for label, split, path, required in splits:
            where = config.display_path(path)
            sink = errors if required else warnings
            if not split["exists"]:
                sink.append(f"Folder '{where}' is missing.")
                continue
            names = list(split["classes"])
            if len(names) == 0:
                sink.append(
                    f"No class folders found inside '{where}'. "
                    "Expected two folders, for example 'Normal' and 'Abnormal'."
                )
            elif len(names) == 1:
                sink.append(
                    f"Only one class folder ('{names[0]}') found inside '{where}'. "
                    "Exactly 2 class folders are required (for example 'Normal' and 'Abnormal'); "
                    "the second class folder is missing."
                )
            elif len(names) > config.REQUIRED_NUM_CLASSES:
                sink.append(
                    f"{len(names)} class folders found inside '{where}' ({', '.join(names)}). "
                    "Binary classification needs exactly 2."
                )
            else:
                for name, count in split["classes"].items():
                    if count == 0:
                        sink.append(
                            f"Class folder '{where}/{name}' contains no supported images "
                            f"({', '.join(sorted(config.DATASET_IMAGE_EXTENSIONS))})."
                        )
                    elif label == "train" and count < min_images:
                        sink.append(
                            f"Class folder '{where}/{name}' has only {count} image(s); "
                            f"at least {min_images} per class are required for a stratified split."
                        )

    if len(train_names) == 2 and len(test_names) == 2 and set(train_names) != set(test_names):
        errors.append(
            "Class folder names in 'test' do not match 'train': "
            f"train = {sorted(train_names)}, test = {sorted(test_names)}."
        )

    class_names = resolve_class_order(train_names) if len(train_names) == 2 else []
    if class_names:
        if {n.lower() for n in class_names} != {"normal", "abnormal"}:
            warnings.append(
                f"Class names are '{class_names[0]}' and '{class_names[1]}' (expected Normal / Abnormal). "
                f"Training will continue; positive class = '{class_names[1]}'."
            )
        counts = [train["classes"].get(n, 0) for n in class_names]
        if min(counts) > 0 and max(counts) / min(counts) > 3:
            warnings.append(
                f"Training set is imbalanced ({class_names[0]}: {counts[0]}, {class_names[1]}: {counts[1]}). "
                "Class weights are used during training."
                if config.USE_CLASS_WEIGHTS
                else "Training set is imbalanced and class weights are disabled in config.py."
            )

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "train_exists": train["exists"],
        "test_exists": test["exists"],
        "train_counts": train["classes"],
        "test_counts": test["classes"],
        "class_names": class_names,
        "negative_class": class_names[0] if class_names else None,
        "positive_class": class_names[1] if class_names else None,
        "train_total": sum(train["classes"].values()),
        "test_total": sum(test["classes"].values()),
    }


def get_overview():
    """Validation report plus display-friendly fields used by the dashboard / dataset page."""
    report = validate_dataset()
    names = report["class_names"] or sorted(
        set(report["train_counts"]) | set(report["test_counts"]), key=str.lower
    )
    class_stats = []
    for name in names:
        tr, te = report["train_counts"].get(name, 0), report["test_counts"].get(name, 0)
        class_stats.append({"name": name, "train": tr, "test": te, "total": tr + te})
    grand_total = sum(c["total"] for c in class_stats) or 0
    for c in class_stats:
        c["share"] = round(100 * c["total"] / grand_total, 1) if grand_total else 0.0

    # Exactly two cards for the dashboard (placeholders when a class is not found yet).
    display = [dict(c) for c in class_stats[:2]]
    for default in ("Normal", "Abnormal"):
        if len(display) < 2 and default.lower() not in {d["name"].lower() for d in display}:
            display.append({"name": default, "train": None, "test": None, "total": None, "share": None})

    report.update(
        {
            "class_stats": class_stats,
            "display_classes": display,
            "grand_total": grand_total,
            "has_data": grand_total > 0,
            "chart": {
                "labels": [c["name"] for c in class_stats],
                "train": [c["train"] for c in class_stats],
                "test": [c["test"] for c in class_stats],
            },
        }
    )
    return report


# --------------------------------------------------------------------------
# Sample collection and integrity checks (used by training / evaluation)
# --------------------------------------------------------------------------
def collect_samples(split_dir, class_names):
    """Return (file_paths, labels). Label = index of the folder name in class_names."""
    paths, labels = [], []
    for index, name in enumerate(class_names):
        images = list_images(Path(split_dir) / name)
        paths.extend(str(p) for p in images)
        labels.extend([index] * len(images))
    return paths, labels


def find_unreadable_images(paths, limit=20):
    """Try to decode every image; return up to `limit` (path, reason) tuples."""
    from preprocessing.image_preprocessing import ImageProcessingError, load_image_rgb

    bad = []
    for path in paths:
        try:
            load_image_rgb(path)
        except ImageProcessingError as exc:
            bad.append((path, str(exc)))
            if len(bad) >= limit:
                break
    return bad


def _md5(path, chunk=1 << 20):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def find_duplicate_files(paths_by_split):
    """
    Detect byte-identical images. `paths_by_split` = {'train': [...], 'test': [...]}.

    Returns {'cross_split': [group, ...], 'within_split': [group, ...]} where a group is
    a list of (split, path). Cross-split duplicates are data leakage.
    """
    groups = defaultdict(list)
    for split, paths in paths_by_split.items():
        for path in paths:
            groups[_md5(path)].append((split, path))
    cross, within = [], []
    for group in groups.values():
        if len(group) > 1:
            (cross if len({s for s, _ in group}) > 1 else within).append(group)
    return {"cross_split": cross, "within_split": within}


# --------------------------------------------------------------------------
# Command line report
# --------------------------------------------------------------------------
def print_report(report):
    print("=" * 64)
    print("DATASET REPORT")
    print("=" * 64)
    print(f"Dataset folder : {config.display_path(config.DATASET_DIR)}")
    names = sorted(set(report["train_counts"]) | set(report["test_counts"]), key=str.lower)
    if names:
        print(f"\n{'Class':<20}{'Train':>10}{'Test':>10}{'Total':>10}")
        print("-" * 50)
        for name in names:
            tr, te = report["train_counts"].get(name, 0), report["test_counts"].get(name, 0)
            print(f"{name:<20}{tr:>10}{te:>10}{tr + te:>10}")
        print("-" * 50)
        print(f"{'TOTAL':<20}{report['train_total']:>10}{report['test_total']:>10}"
              f"{report['train_total'] + report['test_total']:>10}")
    else:
        print("\nNo class folders detected.")
    if report["class_names"]:
        print(f"\nLabel mapping  : 0 = {report['negative_class']}, 1 = {report['positive_class']} (positive class)")
    for message in report["warnings"]:
        print(f"[WARNING] {message}")
    for message in report["errors"]:
        print(f"[ERROR]   {message}")
    print("\nSTATUS: " + ("VALID - ready for training." if report["valid"] else "INVALID - fix the errors above."))
    if not report["valid"]:
        print("\nExpected structure:\n" + EXPECTED_STRUCTURE)


def main():
    config.ensure_directories()
    report = validate_dataset()
    print_report(report)
    if report["train_counts"] or report["test_counts"]:
        try:
            from utils.plotting import plot_class_distribution

            out = plot_class_distribution(report["train_counts"], report["test_counts"])
            print(f"\nClass distribution chart saved to {config.display_path(out)}")
        except Exception as exc:  # plotting must never break the check
            print(f"\n(Could not create class distribution chart: {exc})")
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
