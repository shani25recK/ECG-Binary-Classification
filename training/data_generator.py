"""Batch generator that streams images from disk (keeps memory usage low)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from tensorflow import keras  # noqa: E402

import config  # noqa: E402
from preprocessing.image_preprocessing import preprocess_image_path  # noqa: E402


class ECGSequence(keras.utils.Sequence):
    """
    Yields (images, labels) batches. Images go through the shared preprocessing
    function (RGB, 224x224, scaled to [0, 1]). No augmentation happens here;
    augmentation lives in the model and only runs while training.
    """

    def __init__(self, paths, labels, batch_size=None, shuffle=False, seed=None, **kwargs):
        super().__init__(**kwargs)
        self.paths = np.asarray(paths)
        self.labels = np.asarray(labels, dtype="float32")
        self.batch_size = batch_size or config.BATCH_SIZE
        self.shuffle = shuffle
        self._rng = np.random.default_rng(config.SEED if seed is None else seed)
        self.indices = np.arange(len(self.paths))
        if self.shuffle:
            self._rng.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.paths) / self.batch_size))

    def __getitem__(self, index):
        batch = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
        images = np.stack([preprocess_image_path(self.paths[i]) for i in batch])
        return images, self.labels[batch]

    def on_epoch_end(self):
        if self.shuffle:
            self._rng.shuffle(self.indices)
