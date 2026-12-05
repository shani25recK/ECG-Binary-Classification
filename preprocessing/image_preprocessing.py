"""
Image preprocessing shared by training, evaluation and prediction.

Using ONE implementation everywhere guarantees that images are prepared in
exactly the same way when the model is trained and when it is used.

Pipeline: decode -> RGB (alpha composited on white) -> resize to 224x224
          -> float32 scaled to [0, 1]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402

MAX_PIXELS = 60_000_000  # guard against decompression-bomb style uploads


class ImageProcessingError(ValueError):
    """Raised when an image cannot be read or is unsuitable. Message is user-safe."""


def allowed_file(filename):
    """True if the file name has an allowed upload extension (jpg, jpeg, png)."""
    if not filename or "." not in filename:
        return False
    return filename.rsplit(".", 1)[1].lower() in config.ALLOWED_UPLOAD_EXTENSIONS


def detect_image_format(data):
    """Identify JPEG / PNG from the file signature (not from the file name)."""
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    return None


def decode_image_bytes(data, strict_format=True):
    """
    Decode raw image bytes into an RGB uint8 array of shape (H, W, 3).

    strict_format=True  -> only real JPEG/PNG content is accepted (web uploads)
    strict_format=False -> any format OpenCV understands (dataset files)
    """
    if not data:
        raise ImageProcessingError("The uploaded file is empty.")
    if strict_format and detect_image_format(data) is None:
        raise ImageProcessingError(
            "The file is not a valid JPG or PNG image (its content does not match an image format)."
        )

    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ImageProcessingError("The image is corrupted or could not be decoded.")

    if img.dtype == np.uint16:
        img = (img // 257).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    if img.ndim == 2:                                   # grayscale
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 3:                             # BGR
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif img.shape[2] == 4:                             # BGRA -> composite on white
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        color = img[:, :, 2::-1].astype(np.float32)     # BGR -> RGB
        rgb = (color * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    else:
        raise ImageProcessingError("Unsupported number of image channels.")

    height, width = rgb.shape[:2]
    if height * width > MAX_PIXELS:
        raise ImageProcessingError("The image resolution is too large.")
    if min(height, width) < config.MIN_UPLOAD_IMAGE_SIDE:
        raise ImageProcessingError(
            f"The image is too small ({width}x{height}px). "
            f"Minimum side length is {config.MIN_UPLOAD_IMAGE_SIDE}px."
        )
    return rgb


def load_image_rgb(path):
    """Load an image file (Unicode-safe on Windows) as an RGB uint8 array."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8).tobytes()
    except OSError as exc:
        raise ImageProcessingError(f"Cannot read file '{path}': {exc}") from exc
    return decode_image_bytes(data, strict_format=False)


def preprocess_rgb(rgb):
    """Resize an RGB uint8 image to 224x224 and scale pixel values to [0, 1]."""
    height, width = rgb.shape[:2]
    target_h, target_w = config.IMG_HEIGHT, config.IMG_WIDTH
    interpolation = cv2.INTER_AREA if (height > target_h or width > target_w) else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (target_w, target_h), interpolation=interpolation)
    return resized.astype(np.float32) / 255.0


def preprocess_image_path(path):
    """File path -> float32 array of shape (224, 224, 3). Used by the data generator."""
    return preprocess_rgb(load_image_rgb(path))


def preprocess_for_model(rgb):
    """RGB uint8 image -> float32 batch of shape (1, 224, 224, 3). Used for prediction."""
    return np.expand_dims(preprocess_rgb(rgb), axis=0)
