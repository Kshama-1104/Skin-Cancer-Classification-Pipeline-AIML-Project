import base64
from datetime import datetime
import io
import logging
import os
import shutil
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
    verify_file_sha256,
)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload
Image.MAX_IMAGE_PIXELS = 25_000_000
CORS(app)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

NUM_CLASSES = int(os.getenv("NUM_CLASSES", 2))
MODEL_PATH = os.getenv("MODEL_PATH", "model.pt")
MODEL_NAME = os.getenv("MODEL_NAME", "vit_base_patch16_224")
MODEL_SHA256 = os.getenv("MODEL_SHA256")
DRIVE_FILE_ID = os.getenv("DRIVE_FILE_ID")
HF_HUB_REPO = os.getenv("HF_HUB_REPO")
HF_FILENAME = os.getenv("HF_FILENAME", "model.pt")
ALLOWED_EXTENSIONS = ("png", "jpg", "jpeg")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info("Using device: %s", device)

PREPROCESS_CFG = resolve_preprocess_config(default_image_size=224, default_mode="resize_crop")


def _verify_and_commit_download(tmp_path: str, dest: str, expected_sha256: str) -> bool:
    """Verify SHA-256 of downloaded artifact and atomically move into place."""
    try:
        verify_file_sha256(tmp_path, expected_sha256)
        os.replace(tmp_path, dest)
        logger.info("Verified SHA-256 and saved model to %s", dest)
        return True
    except Exception as exc:
        logger.error("Downloaded model failed SHA-256 verification and was discarded: %s", exc)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        return False


def download_model_from_drive(file_id: str, dest: str, expected_sha256: str) -> bool:
    """Download model from Google Drive via gdown after enforcing MODEL_SHA256."""
    import gdown

    tmp_dest = f"{dest}.download"
    url = f"https://drive.google.com/uc?id={file_id}"
    logger.info("Downloading model from Google Drive id=%s ...", file_id)
    try:
        gdown.download(url, tmp_dest, quiet=False)
        if not os.path.exists(tmp_dest) or os.path.getsize(tmp_dest) == 0:
            logger.error("Google Drive download failed or produced empty file.")
            return False
        return _verify_and_commit_download(tmp_dest, dest, expected_sha256)
    except Exception as exc:
        logger.exception("Exception while downloading from Google Drive: %s", exc)
        if os.path.exists(tmp_dest):
            os.remove(tmp_dest)
        return False


def download_model_from_hf(repo: str, filename: str, dest: str, expected_sha256: str) -> bool:
    """Download model from Hugging Face Hub after enforcing MODEL_SHA256."""
    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        logger.warning("huggingface_hub is not installed.")
        return False

    tmp_dest = f"{dest}.download"
    try:
        logger.info("Downloading %s from Hugging Face repo %s ...", filename, repo)
        cached = hf_hub_download(repo_id=repo, filename=filename)
        shutil.copyfile(cached, tmp_dest)
        return _verify_and_commit_download(tmp_dest, dest, expected_sha256)
    except Exception as exc:
        logger.exception("Error downloading from Hugging Face Hub: %s", exc)
        if os.path.exists(tmp_dest):
            os.remove(tmp_dest)
        return False


if not os.path.exists(MODEL_PATH):
    if DRIVE_FILE_ID or HF_HUB_REPO:
        if not MODEL_SHA256:
            logger.error(
                "Refusing external model download without MODEL_SHA256 checksum pinning. "
                "Set MODEL_SHA256 alongside DRIVE_FILE_ID / HF_HUB_REPO, or provide a local MODEL_PATH."
            )
        else:
            downloaded = False
            if DRIVE_FILE_ID:
                downloaded = download_model_from_drive(DRIVE_FILE_ID, MODEL_PATH, MODEL_SHA256)
            if (not downloaded) and HF_HUB_REPO:
                downloaded = download_model_from_hf(HF_HUB_REPO, HF_FILENAME, MODEL_PATH, MODEL_SHA256)
    else:
        logger.warning(
            "Model file %s not found and no remote source configured. "
            "Provide a local MODEL_PATH or set DRIVE_FILE_ID/HF_HUB_REPO with MODEL_SHA256.",
            MODEL_PATH,
        )

model = None
model_loaded = False
try:
    if os.path.exists(MODEL_PATH):
        model, MODEL_NAME = load_timm_classifier(
            model_path=MODEL_PATH,
            num_classes=NUM_CLASSES,
            device=device,
            model_name=MODEL_NAME,
            expected_sha256=MODEL_SHA256,
            strict=os.getenv("STRICT_LOAD", "true").strip().lower() == "true",
        )
        model_loaded = True
        logger.info("Model (%s) loaded and set to eval mode.", MODEL_NAME)
except Exception as exc:
    logger.exception("Failed to load model safely: %s", exc)
    model = None
    model_loaded = False


@app.route("/")
def index():
    if os.path.exists("index.html"):
        return send_file("index.html")
    return jsonify(
        {
            "message": "Skin Cancer Detection API",
            "version": "3.2",
            "status": "running",
            "model_loaded": model_loaded,
            "endpoints": {
                "/": "Serves web interface (index.html)",
                "/health": "Health check (GET)",
                "/predict": "Image prediction (POST) - form-data 'image' or JSON {'image_base64': '...'}",
            },
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    if not model_loaded or model is None:
        return jsonify({"success": False, "error": "Model not loaded on server"}), 500

    try:
        image = None
        if "image" in request.files:
            image_file = request.files["image"]
            if not image_file or image_file.filename == "":
                return jsonify({"error": "No file selected"}), 400
            if validate_image_extension(image_file.filename, ALLOWED_EXTENSIONS) is None:
                return jsonify({"error": "Invalid file type. Only PNG, JPG, JPEG allowed"}), 400
            try:
                image = Image.open(io.BytesIO(image_file.read()))
                image.load()
            except Exception as exc:
                return jsonify({"error": f"Invalid image data: {exc}"}), 400
        else:
            data = request.get_json(silent=True) or {}
            b64 = data.get("image_base64") or data.get("image")
            if not b64:
                return jsonify({"error": 'No image provided. Use multipart form field "image" or JSON "image_base64"'}), 400
            if isinstance(b64, str) and b64.startswith("data:"):
                b64 = b64.split(",", 1)[1]
            try:
                image_bytes = base64.b64decode(b64)
                image = Image.open(io.BytesIO(image_bytes))
                image.load()
            except Exception:
                return jsonify({"error": "Invalid base64 image data"}), 400

        if not is_valid_skin_image(image, min_size=50, min_unique_colors=6, downsample_for_check=True):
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
            if isinstance(outputs, (list, tuple)):
                outputs = outputs[0]
            logits = outputs["logits"] if isinstance(outputs, dict) and "logits" in outputs else outputs
            if logits.dim() == 1:
                probs_malignant = torch.sigmoid(logits)
                if probs_malignant.numel() == 1:
                    cancer_prob = float(probs_malignant.item())
                    probabilities = torch.tensor([[1 - cancer_prob, cancer_prob]])
                else:
                    probabilities = probs_malignant.unsqueeze(0)
            else:
                probabilities = torch.nn.functional.softmax(logits, dim=1)

        if probabilities.dim() == 1:
            probabilities = probabilities.unsqueeze(0)

        cancer_percentage = (
            float(probabilities[0].max().item() * 100)
            if probabilities.shape[1] < 2
            else float(probabilities[0][1].item() * 100)
        )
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
        logger.exception("Error during prediction")
        return jsonify({"success": False, "error": str(exc), "message": "An error occurred during image analysis"}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "healthy" if model_loaded else "degraded",
            "model_loaded": model_loaded,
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
