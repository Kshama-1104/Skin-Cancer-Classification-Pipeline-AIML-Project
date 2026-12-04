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

NUM_CLASSES = 2
CLASS_LABELS = ["benign", "malignant"]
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


def get_risk_level(predicted_class: str, benign_pct: float, malignant_pct: float) -> str:
    """Determine risk tier label from binary probabilities."""
    if predicted_class == "benign":
        if benign_pct > 90:
            return "Very Low Risk"
        if benign_pct > 75:
            return "Low Risk"
        return "Moderate - Requires Verification"
    if malignant_pct > 90:
        return "High Risk - Immediate Attention Required"
    if malignant_pct > 75:
        return "Elevated Risk - Consult Specialist Soon"
    return "Moderate Risk - Further Testing Needed"


def get_recommendations(predicted_class: str, confidence: float) -> dict:
    """Generate research UI follow-up guidance."""
    del confidence
    if predicted_class == "benign":
        return {
            "urgency": "routine",
            "actions": [
                "Continue regular skin monitoring",
                "Schedule routine dermatology check-ups",
                "Practice sun protection measures",
                "Monitor for any changes in size, shape, or color",
            ],
        }
    return {
        "urgency": "urgent",
        "actions": [
            "Consult a dermatologist immediately",
            "Request professional biopsy examination",
            "Do not delay medical consultation",
            "Bring these results to your appointment",
            "Consider getting a second opinion",
        ],
    }


@app.route("/")
def index():
    """Serve the HTML frontend or endpoint summary."""
    if os.path.exists("index.html"):
        return send_file("index.html")
    return jsonify(
        {
            "message": "Skin Cancer Detection API",
            "version": "2.0",
            "status": "running",
            "endpoints": {
                "/": "Serves web interface",
                "/health": "Health check (GET)",
                "/predict": "Image prediction (POST)",
                "/stats": "Model statistics (GET)",
            },
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Handle image prediction requests."""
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

        image_tensor = preprocess_pil_image(image, PREPROCESS_CFG).to(device)
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        benign_prob = float(probabilities[0][0].item())
        malignant_prob = float(probabilities[0][1].item())
        benign_pct = benign_prob * 100
        malignant_pct = malignant_prob * 100
        predicted_class = CLASS_LABELS[predicted.item()]
        confidence_value = float(confidence.item())

        result = {
            "success": True,
            "timestamp": datetime.now().isoformat(),
            "predicted_class": predicted_class,
            "confidence": confidence_value,
            "risk_level": get_risk_level(predicted_class, benign_pct, malignant_pct),
            "percentages": {"benign": benign_pct, "malignant": malignant_pct},
            "all_probabilities": {"benign": benign_prob, "malignant": malignant_prob},
            "interpretation": {
                "primary_finding": f"{predicted_class.capitalize()} tissue detected",
                "confidence_level": f"{confidence_value * 100:.1f}%",
                "benign_likelihood": f"{benign_pct:.1f}%",
                "malignant_likelihood": f"{malignant_pct:.1f}%",
            },
            "recommendations": get_recommendations(predicted_class, confidence_value),
            "disclaimer": "This is a preliminary research screening tool. Always consult a qualified healthcare professional for diagnosis.",
        }
        return jsonify(result)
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
            "num_classes": NUM_CLASSES,
            "class_labels": CLASS_LABELS,
            "model_type": MODEL_NAME,
            "preprocess_mode": PREPROCESS_CFG.mode,
            "timestamp": datetime.now().isoformat(),
        }
    )


@app.route("/stats", methods=["GET"])
def stats():
    """Get model statistics."""
    try:
        param_count = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return jsonify(
            {
                "model_info": {
                    "architecture": MODEL_NAME,
                    "total_parameters": param_count,
                    "trainable_parameters": trainable_params,
                    "classes": CLASS_LABELS,
                    "input_size": f"{PREPROCESS_CFG.image_size}x{PREPROCESS_CFG.image_size}",
                    "preprocess_mode": PREPROCESS_CFG.mode,
                    "device": str(device),
                },
                "system_info": {
                    "cuda_available": torch.cuda.is_available(),
                    "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
                },
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    host, port, debug = resolve_server_bind(default_port=5000)
    app.run(debug=debug, host=host, port=port)
