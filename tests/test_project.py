"""
Smoke / unit tests that run WITHOUT TensorFlow and WITHOUT a real dataset.

    python -m unittest discover -s tests -v

Tests that need image files create tiny temporary images in a temp folder
(never inside dataset/), purely to exercise validation logic.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
from preprocessing import image_preprocessing as ip  # noqa: E402
from utils import dataset_utils, results_utils  # noqa: E402


def _png_bytes(width=64, height=64, channels=3):
    shape = (height, width) if channels == 1 else (height, width, channels)
    ok, buf = cv2.imencode(".png", np.random.randint(0, 255, shape, dtype=np.uint8))
    assert ok
    return buf.tobytes()


def _make_split(root, split, counts):
    for name, n in counts.items():
        folder = root / split / name
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            (folder / f"img_{i}.png").write_bytes(_png_bytes())


class DatasetValidationTests(unittest.TestCase):
    def _patched(self, root):
        return mock.patch.multiple(config, DATASET_DIR=root, TRAIN_DIR=root / "train", TEST_DIR=root / "test")

    def test_missing_dataset_reports_errors(self):
        with tempfile.TemporaryDirectory() as tmp, self._patched(Path(tmp) / "nope"):
            report = dataset_utils.validate_dataset()
            self.assertFalse(report["valid"])
            self.assertTrue(report["errors"])

    def test_single_class_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_split(root, "train", {"Normal": 12})
            _make_split(root, "test", {"Normal": 3, "Abnormal": 3})
            with self._patched(root):
                report = dataset_utils.validate_dataset()
            self.assertFalse(report["valid"])
            self.assertTrue(any("Only one class folder" in e for e in report["errors"]))

    def test_three_classes_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_split(root, "train", {"A": 12, "B": 12, "C": 12})
            _make_split(root, "test", {"A": 2, "B": 2})
            with self._patched(root):
                report = dataset_utils.validate_dataset()
            self.assertFalse(report["valid"])

    def test_valid_dataset_and_label_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_split(root, "train", {"Normal": 12, "Abnormal": 14})
            _make_split(root, "test", {"Normal": 3, "Abnormal": 4})
            with self._patched(root):
                report = dataset_utils.validate_dataset()
                paths, labels = dataset_utils.collect_samples(config.TRAIN_DIR, report["class_names"])
                overview = dataset_utils.get_overview()
            self.assertTrue(report["valid"], report["errors"])
            self.assertEqual(report["class_names"], ["Normal", "Abnormal"])  # positive class last
            self.assertEqual(report["train_total"], 26)
            self.assertEqual(report["test_total"], 7)
            self.assertEqual(len(paths), 26)
            self.assertEqual(sum(labels), 14)  # label 1 = Abnormal
            self.assertEqual(len(overview["display_classes"]), 2)

    def test_mismatched_test_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_split(root, "train", {"Normal": 12, "Abnormal": 12})
            _make_split(root, "test", {"Normal": 3, "Other": 3})
            with self._patched(root):
                report = dataset_utils.validate_dataset()
            self.assertFalse(report["valid"])

    def test_duplicate_leakage_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.png", Path(tmp) / "b.png"
            data = _png_bytes()
            a.write_bytes(data)
            b.write_bytes(data)
            found = dataset_utils.find_duplicate_files({"train": [str(a)], "test": [str(b)]})
            self.assertEqual(len(found["cross_split"]), 1)

    def test_resolve_class_order(self):
        self.assertEqual(dataset_utils.resolve_class_order(["Normal", "Abnormal"]), ["Normal", "Abnormal"])
        self.assertEqual(dataset_utils.resolve_class_order(["cat", "dog"]), ["cat", "dog"])
        with self.assertRaises(ValueError):
            dataset_utils.resolve_class_order(["a"])


class PreprocessingTests(unittest.TestCase):
    def test_png_roundtrip_shape_and_range(self):
        rgb = ip.decode_image_bytes(_png_bytes(300, 200))
        batch = ip.preprocess_for_model(rgb)
        self.assertEqual(batch.shape, (1, 224, 224, 3))
        self.assertEqual(batch.dtype, np.float32)
        self.assertTrue(0.0 <= batch.min() and batch.max() <= 1.0)

    def test_grayscale_is_converted_to_rgb(self):
        rgb = ip.decode_image_bytes(_png_bytes(channels=1))
        self.assertEqual(rgb.shape[2], 3)

    def test_invalid_content_rejected(self):
        with self.assertRaises(ip.ImageProcessingError):
            ip.decode_image_bytes(b"this is not an image")
        with self.assertRaises(ip.ImageProcessingError):
            ip.decode_image_bytes(b"")
        with self.assertRaises(ip.ImageProcessingError):
            ip.decode_image_bytes(b"\x89PNG\r\n\x1a\n" + b"corrupt")

    def test_allowed_file(self):
        self.assertTrue(ip.allowed_file("a.JPG"))
        self.assertTrue(ip.allowed_file("a.jpeg"))
        self.assertFalse(ip.allowed_file("a.gif"))
        self.assertFalse(ip.allowed_file("noext"))


class MetricsTests(unittest.TestCase):
    def test_compute_metrics_known_values(self):
        from training.evaluate import compute_metrics

        # labels: 0 = Normal, 1 = Abnormal (positive)
        y_true = [0, 0, 0, 0, 1, 1, 1, 1]
        probs = [0.1, 0.2, 0.6, 0.3, 0.9, 0.8, 0.4, 0.7]  # preds: 0 0 1 0 1 1 0 1
        m = compute_metrics(y_true, probs, ["Normal", "Abnormal"], 0.5)
        self.assertEqual(m["confusion_matrix"], [[3, 1], [1, 3]])
        self.assertEqual(m["confusion_matrix_cells"], {"tn": 3, "fp": 1, "fn": 1, "tp": 3})
        self.assertAlmostEqual(m["test_accuracy"], 0.75)
        self.assertAlmostEqual(m["positive_class_metrics"]["precision"], 0.75)
        self.assertAlmostEqual(m["positive_class_metrics"]["recall"], 0.75)
        self.assertAlmostEqual(m["per_class"]["Normal"]["recall"], 0.75)
        self.assertEqual(m["positive_class"], "Abnormal")
        json.dumps(m)  # must be JSON serialisable


class FlaskAppTests(unittest.TestCase):
    """App must work with NO dataset and NO trained model."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls._patch = mock.patch.multiple(
            config,
            DATASET_DIR=root / "dataset", TRAIN_DIR=root / "dataset" / "train", TEST_DIR=root / "dataset" / "test",
            MODEL_PATH=root / "m.keras", CLASS_LABELS_PATH=root / "labels.json",
            EVALUATION_JSON_PATH=root / "eval.json", HISTORY_JSON_PATH=root / "hist.json",
        )
        cls._patch.start()
        import app as app_module

        cls.client = app_module.create_app().test_client()

    @classmethod
    def tearDownClass(cls):
        cls._patch.stop()
        cls._tmp.cleanup()

    def test_all_pages_load(self):
        for url in ("/", "/predict", "/performance", "/dataset", "/about"):
            with self.subTest(url=url):
                self.assertEqual(self.client.get(url).status_code, 200)

    def test_not_trained_messages(self):
        self.assertIn(b"MODEL NOT TRAINED YET", self.client.get("/").data)
        self.assertIn(b"MODEL NOT TRAINED YET", self.client.get("/performance").data)
        self.assertIn(b"MODEL NOT TRAINED YET", self.client.get("/predict").data)

    def test_no_fake_numbers_without_model(self):
        html = self.client.get("/performance").data.decode()
        self.assertNotIn("Test accuracy", html)
        self.assertIn("Not evaluated", self.client.get("/").data.decode())

    def test_predict_rejected_without_model(self):
        response = self.client.post("/predict", data={})
        self.assertEqual(response.status_code, 503)
        self.assertIn("MODEL NOT TRAINED YET", response.get_json()["error"])

    def test_dataset_page_explains_missing_dataset(self):
        html = self.client.get("/dataset").data.decode()
        self.assertIn("not ready", html)

    def test_unknown_page_404(self):
        self.assertEqual(self.client.get("/nope").status_code, 404)

    def test_results_file_only_png(self):
        self.assertEqual(self.client.get("/results-files/reports/evaluation_results.json").status_code, 404)


class FlaskPredictValidationTests(unittest.TestCase):
    """With a (mocked) available model, uploads are validated and probabilities returned."""

    def test_upload_validation_and_response_shape(self):
        import io

        import app as app_module

        fake_state = {"status": "trained", "label": "x", "model_exists": True, "labels_exist": True,
                      "labels": None, "tensorflow_installed": True, "accuracy": None}
        fake_result = {"predicted_class": "Normal", "is_positive_class": False, "confidence": 92.0,
                       "probabilities": [{"class": "Normal", "probability": 92.0},
                                         {"class": "Abnormal", "probability": 8.0}],
                       "positive_class": "Abnormal", "threshold": 0.5}
        client = app_module.create_app().test_client()
        with mock.patch.object(results_utils, "model_state", return_value=fake_state), \
                mock.patch.object(app_module, "predict_image", return_value=fake_result):
            bad_type = client.post("/predict", data={"ecg_image": (io.BytesIO(b"x"), "a.gif")})
            self.assertEqual(bad_type.status_code, 400)
            fake_png = client.post("/predict", data={"ecg_image": (io.BytesIO(b"not an image"), "a.png")})
            self.assertEqual(fake_png.status_code, 400)
            none = client.post("/predict", data={})
            self.assertEqual(none.status_code, 400)
            good = client.post("/predict", data={"ecg_image": (io.BytesIO(_png_bytes()), "ecg.png")})
            self.assertEqual(good.status_code, 200)
            self.assertTrue(good.get_json()["success"])


if __name__ == "__main__":
    unittest.main()
