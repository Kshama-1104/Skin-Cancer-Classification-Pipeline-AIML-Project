import io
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

NUM_CLASSES = 2
CLASS_LABELS = ["benign", "malignant"]
MODEL_PATH = os.environ.get("MODEL_PATH", "model.pt")
MODEL_NAME = os.environ.get("MODEL_NAME", "vit_base_patch16_224")
MODEL_SHA256 = os.environ.get("MODEL_SHA256")
ALLOWED_EXTENSIONS = ("png", "jpg", "jpeg", "webp")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PREPROCESS_CFG = resolve_preprocess_config(default_image_size=224, default_mode="resize_crop")

model, MODEL_NAME = load_timm_classifier(
    model_path=MODEL_PATH,
    num_classes=NUM_CLASSES,
    device=device,
    model_name=MODEL_NAME,
    expected_sha256=MODEL_SHA256,
)


@app.route("/")
def index():
    """Serve the HTML frontend."""
    if os.path.exists("index.html"):
        return send_file("index.html")
    return jsonify(
        {
            "message": "ViT Image Classifier API",
            "endpoints": {
                "/": "This page (serves index.html if available)",
                "/health": "Health check (GET)",
                "/predict": "Image prediction (POST)",
            },
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image provided"}), 400

        image_file = request.files["image"]
        if not image_file or image_file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        if validate_image_extension(image_file.filename, ALLOWED_EXTENSIONS) is None:
            return jsonify({"error": "Invalid file type. Only PNG, JPG, JPEG, WEBP allowed"}), 400

        try:
            image = Image.open(io.BytesIO(image_file.read()))
            image.load()
        except Exception as exc:
            return jsonify({"error": f"Invalid image data: {exc}"}), 400

        image_tensor = preprocess_pil_image(image, PREPROCESS_CFG).to(device)
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        return jsonify(
            {
                "predicted_class": CLASS_LABELS[predicted.item()],
                "confidence": float(confidence.item()),
                "all_probabilities": {
                    CLASS_LABELS[i]: float(probabilities[0][i].item())
                    for i in range(len(CLASS_LABELS))
                },
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "healthy",
            "model_loaded": True,
            "device": str(device),
            "num_classes": NUM_CLASSES,
            "model_type": MODEL_NAME,
            "preprocess_mode": PREPROCESS_CFG.mode,
        }
    )


if __name__ == "__main__":
    host, port, debug = resolve_server_bind(default_port=5000)
    app.run(debug=debug, host=host, port=port)
