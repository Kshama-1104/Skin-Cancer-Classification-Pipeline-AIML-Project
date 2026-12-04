"""Diagnostic check script for legacy Keras CLI predictor prerequisites.

Simulated predictions were removed so synthetic outputs cannot be mistaken for
real neural-network inference. Use `working_real_predictor.py` (with Keras 3 /
TensorFlow 2.16+) or `skin cancer deploy web page/server.py` for genuine inference.
"""

import os
import sys

import cv2


def check_models():
    """Check which expected legacy .keras model files exist in the working directory."""
    model_files = {
        "CNN": "cnn.keras",
        "MobileNet": "mobilenet.keras",
        "EfficientNet": "efficientnet.keras",
        "Inception": "inception.keras",
        "DenseNet": "desnet.keras",
    }

    existing_models = {}
    for name, file_path in model_files.items():
        if os.path.exists(file_path):
            file_size = os.path.getsize(file_path) / (1024 * 1024)
            existing_models[name] = {"path": file_path, "size_mb": file_size}
            print(f"[OK] {name}: {file_path} ({file_size:.1f} MB)")
        else:
            print(f"[MISSING] {name}: {file_path} - NOT FOUND")

    return existing_models


def check_image(image_path):
    """Check if test image exists and can be decoded by OpenCV."""
    if not os.path.exists(image_path):
        print(f"[MISSING] Test image {image_path} not found.")
        return None

    try:
        img = cv2.imread(image_path)
        if img is None:
            print(f"[ERROR] Could not decode image {image_path}")
            return None
        height, width, channels = img.shape
        print(f"[OK] Test image loaded: {width}x{height} pixels, {channels} channels")
        return img
    except Exception as exc:
        print(f"[ERROR] Error loading image: {exc}")
        return None


def main() -> int:
    """Verify local .keras checkpoints and TensorFlow availability without faking inference."""
    print("SKIN CANCER PREDICTION TOOL - SYSTEM CHECK")
    print("=" * 60)

    existing_models = check_models()
    test_image = "1.png"
    img = check_image(test_image)

    tf_version = None
    try:
        import tensorflow as tf

        tf_version = tf.__version__
        print(f"[OK] TensorFlow version: {tf_version}")
    except Exception as exc:
        print(f"[MISSING] TensorFlow unavailable: {exc}")

    print("\nSimulated fallback predictions are disabled.")
    if not existing_models or img is None or tf_version is None:
        print("Cannot run real inference. Provide valid .keras weights, TensorFlow >= 2.16.0, "
              "or use `working_real_predictor.py` / `skin cancer deploy web page/server.py`.")
        return 1

    print("Environment diagnostics passed. Run `python working_real_predictor.py` for genuine inference.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
