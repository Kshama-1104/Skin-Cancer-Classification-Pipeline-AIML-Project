"""Environment and model-format check utility for legacy multi-model Keras CLI workflow.

Random/heuristic fallback scoring (`np.random.normal`) has been removed so genuine
deep-learning inference is never substituted by synthetic numbers.
"""

import os
import sys

import cv2


def check_system():
    """Verify presence of local .keras model files and sample image `1.png`."""
    print("LEGACY KERAS MODEL DIAGNOSTIC CHECK")
    print("=" * 60)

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
            existing_models[name] = file_size
            print(f"[OK] {name}: {file_path} ({file_size:.1f} MB)")
        else:
            print(f"[MISSING] {name}: {file_path} - NOT FOUND")

    test_image = "1.png"
    if not os.path.exists(test_image):
        print(f"[MISSING] Test image {test_image} not found.")
        return existing_models, None

    img = cv2.imread(test_image)
    if img is None:
        print(f"[ERROR] Could not load image {test_image}")
        return existing_models, None

    height, width, _ = img.shape
    print(f"[OK] Test image loaded: {width}x{height} pixels")
    return existing_models, test_image


def try_tensorflow_import():
    """Attempt to import TensorFlow and report version."""
    try:
        import tensorflow as tf

        print(f"[OK] TensorFlow imported successfully: {tf.__version__}")
        return tf
    except Exception as exc:
        print(f"[ERROR] TensorFlow import failed: {exc}")
        return None


def main() -> int:
    existing_models, test_image = check_system()
    tf = try_tensorflow_import()

    print("\nHeuristic/random fallback predictions have been removed.")
    if not existing_models or test_image is None or tf is None:
        print("Cannot run inference. Upgrade to TensorFlow >= 2.16.0 (Keras 3), provide local "
              ".keras checkpoints, and run `working_real_predictor.py` or `skin cancer deploy web page/server.py`.")
        return 1

    print("Prerequisites present; run `working_real_predictor.py` for real model evaluation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
