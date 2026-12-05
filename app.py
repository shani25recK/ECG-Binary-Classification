"""
Flask web application for ECG image classification (Normal vs Abnormal)."""
import logging
import uuid
from datetime import datetime

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

import config
from preprocessing.image_preprocessing import ImageProcessingError, allowed_file, decode_image_bytes
from utils import dataset_utils, results_utils
from utils.prediction import ModelNotAvailableError, predict_image

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ecg_app")


def create_app():
    config.ensure_directories()
    app = Flask(__name__)
    app.config["SECRET_KEY"] = config.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024

    # ------------------------------------------------------------------ helpers
    @app.template_filter("pct")
    def pct(value, digits=2):
        """0.9231 -> '92.31%' ; None -> '—'"""
        return "—" if value is None else f"{value * 100:.{digits}f}%"

    @app.template_filter("num")
    def num(value, digits=4):
        return "—" if value is None else f"{value:.{digits}f}"

    @app.template_filter("intfmt")
    def intfmt(value):
        return "—" if value is None else f"{value:,}"

    @app.context_processor
    def inject_globals():
        return {
            "model": results_utils.model_state(),
            "project_title": config.PROJECT_TITLE,
            "project_subtitle": config.PROJECT_SUBTITLE,
            "disclaimer": config.DISCLAIMER,
            "year": datetime.now().year,
        }

    def json_error(message, status):
        return jsonify(success=False, error=message), status

    # ------------------------------------------------------------------- pages
    @app.route("/")
    def index():
        return render_template("index.html", dataset=dataset_utils.get_overview(),
                               history=results_utils.summarize_history(results_utils.load_history()))

    @app.route("/dataset")
    def dataset():
        return render_template("dataset.html", dataset=dataset_utils.get_overview(),
                               structure=dataset_utils.EXPECTED_STRUCTURE,
                               train_dir=config.display_path(config.TRAIN_DIR),
                               test_dir=config.display_path(config.TEST_DIR),
                               min_images=config.MIN_IMAGES_PER_CLASS,
                               val_split=round(config.VALIDATION_SPLIT * 100),
                               graph=results_utils.graph_info()["distribution"])

    @app.route("/performance")
    def performance():
        return render_template("performance.html",
                               evaluation=results_utils.load_evaluation(),
                               history=results_utils.summarize_history(results_utils.load_history()),
                               graphs=results_utils.graph_info())

    @app.route("/about")
    def about():
        return render_template("about.html", cfg=config.training_summary(),
                               dataset_dir=config.display_path(config.DATASET_DIR))

    # ----------------------------------------------------------- prediction API
    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        if request.method == "GET":
            return render_template("predict.html", max_mb=config.MAX_UPLOAD_MB,
                                   allowed=", ".join(sorted(e.upper() for e in config.ALLOWED_UPLOAD_EXTENSIONS)))

        state = results_utils.model_state()
        if state["status"] == "not_trained":
            return json_error(f"{results_utils.NOT_TRAINED_MESSAGE}. Add the dataset and train the CNN first "
                              "(python -m training.train).", 503)

        upload = request.files.get("ecg_image")
        if upload is None or upload.filename == "":
            return json_error("No image was uploaded. Please choose an ECG image.", 400)
        if not allowed_file(upload.filename):
            return json_error("Unsupported file type. Please upload a JPG, JPEG or PNG image.", 400)

        data = upload.read()
        try:
            image = decode_image_bytes(data)
        except ImageProcessingError as exc:
            return json_error(str(exc), 400)

        try:
            result = predict_image(image)
        except ModelNotAvailableError as exc:
            return json_error(str(exc), 503)
        except Exception:  # noqa: BLE001 - never leak internals to the browser
            logger.exception("Prediction failed")
            return json_error("The prediction failed because of an internal error. See the server log.", 500)

        if config.SAVE_UPLOADS:
            suffix = ".png" if data[:4] == b"\x89PNG" else ".jpg"
            (config.UPLOAD_FOLDER / f"{uuid.uuid4().hex}{suffix}").write_bytes(data)
        return jsonify(success=True, result=result)

    # ------------------------------------------------------------- static results
    @app.route("/results-files/<path:filename>")
    def results_file(filename):
        """Serve generated graphs from results/ (PNG only; path traversal is blocked by Flask)."""
        if not filename.lower().endswith(".png"):
            abort(404)
        return send_from_directory(config.RESULTS_DIR, filename)

    # ------------------------------------------------------------------- errors
    @app.errorhandler(413)
    def too_large(_error):
        message = f"The file is too large. Maximum allowed size is {config.MAX_UPLOAD_MB} MB."
        if request.path == "/predict":
            return json_error(message, 413)
        return render_template("error.html", code=413, message=message), 413

    @app.errorhandler(404)
    def not_found(_error):
        return render_template("error.html", code=404, message="The page you are looking for does not exist."), 404

    @app.errorhandler(500)
    def server_error(_error):
        return render_template("error.html", code=500, message="Something went wrong on the server."), 500

    return app


app = create_app()

if __name__ == "__main__":
    print(f"\n  ECG Classification app running at http://{config.HOST}:{config.PORT}\n")
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG, use_reloader=False)
