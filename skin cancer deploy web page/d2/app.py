from datetime import datetime
import io
import logging
import os
import sys

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from PIL import Image
import torch

PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from inference_utils import (  # noqa: E402
    is_valid_skin_image,
    load_timm_classifier,
    preprocess_pil_image,
    resolve_preprocess_config,
    resolve_server_bind,
    validate_image_extension,
)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload
Image.MAX_IMAGE_PIXELS = 25_000_000
CORS(app)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

NUM_CLASSES = int(os.environ.get("NUM_CLASSES", 2))
MODEL_PATH = os.environ.get("MODEL_PATH", "model.pt")
MODEL_NAME = os.environ.get("MODEL_NAME", "vit_base_patch16_224")
MODEL_SHA256 = os.environ.get("MODEL_SHA256")
ALLOWED_EXTENSIONS = ("png", "jpg", "jpeg")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info("Using device: %s", device)

PREPROCESS_CFG = resolve_preprocess_config(default_image_size=224, default_mode="resize_crop")

try:
    logger.info("Loading model (%s) from %s...", MODEL_NAME, MODEL_PATH)
    model, MODEL_NAME = load_timm_classifier(
        model_path=MODEL_PATH,
        num_classes=NUM_CLASSES,
        device=device,
        model_name=MODEL_NAME,
        expected_sha256=MODEL_SHA256,
    )
    logger.info("Model loaded successfully.")
except Exception as exc:
    logger.error("Error loading model: %s", exc)
    logger.error("Ensure MODEL_PATH points to a valid state_dict compatible with %s", MODEL_NAME)
    raise


@app.route("/")
def index():
    """Serve the HTML frontend."""
    if os.path.exists("index.html"):
        return send_file("index.html")
    return jsonify(
        {
            "message": "Skin Cancer Detection API",
            "version": "3.0",
            "status": "running",
            "endpoints": {"/": "Serves web interface", "/health": "Health check (GET)", "/predict": "Image prediction (POST)"},
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Handle image prediction requests returning cancer percentage."""
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image provided"}), 400

        image_file = request.files["image"]
        if not image_file or image_file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        if validate_image_extension(image_file.filename, ALLOWED_EXTENSIONS) is None:
            return jsonify({"error": "Invalid file type. Only PNG, JPG, JPEG allowed"}), 400

        logger.info("Processing image: %s", image_file.filename)
        try:
            image = Image.open(io.BytesIO(image_file.read()))
            image.load()
        except Exception as exc:
            return jsonify({"error": f"Invalid image data: {exc}"}), 400

        if not is_valid_skin_image(image, min_size=50, min_unique_colors=10, downsample_for_check=False):
            return jsonify(
                {
                    "success": True,
                    "timestamp": datetime.now().isoformat(),
                    "cancer_percentage": 0.0,
                    "message": "Image does not appear to be a valid skin lesion image",
                    "disclaimer": "This is a preliminary screening tool. Always consult a qualified healthcare professional for diagnosis.",
                }
            )

        image_tensor = preprocess_pil_image(image, PREPROCESS_CFG).to(device)
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)

        cancer_percentage = float(probabilities[0][1].item() * 100)
        max_prob = float(torch.max(probabilities).item())
        if max_prob < 0.55:
            cancer_percentage = 0.0
            message = "Unable to confidently analyze this image. Please ensure it is a clear photo of a skin lesion."
        else:
            message = "Analysis complete"

        return jsonify(
            {
                "success": True,
                "timestamp": datetime.now().isoformat(),
                "cancer_percentage": round(cancer_percentage, 2),
                "message": message,
                "disclaimer": "This is a preliminary screening tool. Always consult a qualified healthcare professional for diagnosis.",
            }
        )
    except Exception as exc:
        logger.error("Error during prediction: %s", exc, exc_info=True)
        return jsonify({"success": False, "error": str(exc), "message": "An error occurred during image analysis"}), 500


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify(
        {
            "status": "healthy",
            "model_loaded": True,
            "device": str(device),
            "model_type": MODEL_NAME,
            "preprocess_mode": PREPROCESS_CFG.mode,
            "timestamp": datetime.now().isoformat(),
        }
    )


@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    host, port, debug = resolve_server_bind(default_port=5000)
    app.run(debug=debug, host=host, port=port)
