import io
import os
from typing import Tuple

from PIL import Image
import torch
from flask import Flask, jsonify, request, send_from_directory

from inference_utils import (
    load_labels,
    preprocess_pil_image,
    resolve_preprocess_config,
    resolve_server_bind,
    safe_load_checkpoint,
    validate_image_extension,
    verify_file_sha256,
)


app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload
Image.MAX_IMAGE_PIXELS = 25_000_000

ALLOWED_EXTENSIONS = ("png", "jpg", "jpeg", "webp")


def load_model(model_path: str) -> torch.nn.Module:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    expected_sha256 = os.environ.get("MODEL_SHA256")
    if expected_sha256:
        verify_file_sha256(model_path, expected_sha256)

    # Prefer TorchScript archives for deployment
    try:
        scripted = torch.jit.load(model_path, map_location=torch.device("cpu"))
        scripted.eval()
        return scripted
    except Exception as jit_exc:
        obj = safe_load_checkpoint(
            model_path,
            device=torch.device("cpu"),
            expected_sha256=expected_sha256,
        )
        if isinstance(obj, dict) and not hasattr(obj, "forward"):
            raise RuntimeError(
                "Loaded checkpoint is a state_dict (parameters only). "
                "Export a TorchScript archive with export_to_torchscript.py first "
                "and set MODEL_PATH to that scripted .pt file."
            ) from jit_exc
        raise RuntimeError(
            "Model file is neither a valid TorchScript archive nor an exported model."
        ) from jit_exc


MODEL_PATH = os.environ.get("MODEL_PATH", "model.pt")
PREPROCESS_CFG = resolve_preprocess_config(default_image_size=224, default_mode="resize_crop")
LABELS = load_labels()
MODEL = load_model(MODEL_PATH)


def postprocess_output(output: torch.Tensor) -> Tuple[int, float]:
    if output.ndim == 2 and output.size(0) == 1:
        output = output[0]
    if output.ndim == 1:
        probs = torch.softmax(output, dim=0)
        score, idx = torch.max(probs, dim=0)
        return int(idx.item()), float(score.item())
    raise ValueError("Model output shape not supported for simple argmax.")


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "healthy",
            "model_loaded": True,
            "model_path": MODEL_PATH,
            "labels": LABELS,
            "preprocess": {
                "mode": PREPROCESS_CFG.mode,
                "resize_size": PREPROCESS_CFG.resize_size,
                "image_size": PREPROCESS_CFG.image_size,
                "normalize_mode": PREPROCESS_CFG.normalize_mode,
            },
        }
    )


@app.post("/predict")
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file uploaded with field name 'image'"}), 400
    file = request.files["image"]
    if not file or not file.filename:
        return jsonify({"error": "No image file selected"}), 400
    if validate_image_extension(file.filename, ALLOWED_EXTENSIONS) is None:
        return jsonify({"error": "Invalid file type. Allowed: PNG, JPG, JPEG, WEBP"}), 400
    try:
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Invalid image: {exc}"}), 400

    try:
        input_tensor = preprocess_pil_image(image, PREPROCESS_CFG)
        with torch.no_grad():
            output = MODEL(input_tensor)
        pred_idx, confidence = postprocess_output(output)
        response = {"predicted_index": pred_idx, "confidence": confidence}
        if LABELS and 0 <= pred_idx < len(LABELS):
            response["label"] = LABELS[pred_idx]
        return jsonify(response)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    host, port, debug = resolve_server_bind(default_port=8000)
    app.run(host=host, port=port, debug=debug)
