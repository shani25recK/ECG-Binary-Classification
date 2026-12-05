import random
import shutil
import hashlib
from pathlib import Path
from collections import defaultdict

# =====================================
# 1. CONFIGURATION
# =====================================

# Original 2-class dataset ka location
SOURCE_DIR = Path(r"E:\ECG_Dataset")

# Binary project ka dataset folder
DEST_DIR = Path("dataset")

# Supported image formats
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

TRAIN_RATIO = 0.80
RANDOM_SEED = 42

# Original class folder names
NORMAL_SOURCE = (
    "Normal Person ECG Images (284x12=3408)"
)

ABNORMAL_SOURCE = (
    "ECG Images of Patient that have abnormal heartbeat (233x12=2796)"
)

# =====================================
# 2. HELPER FUNCTIONS
# =====================================

def get_hash(file_path):
    """Generate SHA256 hash of an image."""

    sha = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha.update(chunk)

    return sha.hexdigest()


def get_images(folder):
    """Collect images recursively."""

    return [
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]


# =====================================
# 3. CHECK SOURCE DATASET
# =====================================

normal_folder = SOURCE_DIR / NORMAL_SOURCE
abnormal_folder = SOURCE_DIR / ABNORMAL_SOURCE

if not normal_folder.is_dir():
    raise FileNotFoundError(
        f"Normal folder not found: {normal_folder}"
    )

if not abnormal_folder.is_dir():
    raise FileNotFoundError(
        f"Abnormal folder not found: {abnormal_folder}"
    )

normal_images = get_images(normal_folder)
abnormal_images = get_images(abnormal_folder)

print("\nOriginal dataset images:")
print("Normal:", len(normal_images))
print("Abnormal:", len(abnormal_images))

# =====================================
# 4. REMOVE DUPLICATES
# =====================================

all_images = {
    "Normal": normal_images,
    "Abnormal": abnormal_images
}

seen_hashes = {}
clean_images = defaultdict(list)

for class_name, images in all_images.items():

    for image_path in images:

        image_hash = get_hash(image_path)

        if image_hash in seen_hashes:

            previous_class = seen_hashes[image_hash]

            if previous_class != class_name:
                raise ValueError(
                    "Same image found in two different "
                    "classes. Check the labels manually:\n"
                    f"{image_path}"
                )

            continue

        seen_hashes[image_hash] = class_name
        clean_images[class_name].append(image_path)

print("\nAfter duplicate removal:")
print("Normal:", len(clean_images["Normal"]))
print("Abnormal:", len(clean_images["Abnormal"]))

# =====================================
# 5. SPLIT TRAIN AND TEST
# =====================================

random.seed(RANDOM_SEED)

# Do not overwrite an existing dataset accidentally
existing_images = [
    p for p in DEST_DIR.rglob("*")
    if p.is_file()
    and p.suffix.lower() in IMAGE_EXTENSIONS
]

if existing_images:
    raise FileExistsError(
        "Dataset already contains images. "
        "Please backup existing dataset first."
    )

for class_name, images in clean_images.items():

    if len(images) < 2:
        raise ValueError(
            f"Not enough images in {class_name}"
        )

    random.shuffle(images)

    split_index = int(len(images) * TRAIN_RATIO)

    train_images = images[:split_index]
    test_images = images[split_index:]

    if len(train_images) < 10 or len(test_images) < 1:
        raise ValueError(
            f"Not enough images for {class_name}"
        )

    # Create folders
    train_dir = DEST_DIR / "train" / class_name
    test_dir = DEST_DIR / "test" / class_name

    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    # Copy training images
    for i, image in enumerate(train_images):
        extension = image.suffix.lower()
        shutil.copy2(
            image,
            train_dir / f"{class_name}_{i:05d}{extension}"
        )

    # Copy testing images
    for i, image in enumerate(test_images):
        extension = image.suffix.lower()
        shutil.copy2(
            image,
            test_dir / f"{class_name}_{i:05d}{extension}"
        )

    print(f"\n{class_name}")
    print("Train:", len(train_images))
    print("Test:", len(test_images))

print("\n================================")
print("BINARY DATASET CREATED SUCCESSFULLY")
print("================================")
print("Location:", DEST_DIR.resolve())