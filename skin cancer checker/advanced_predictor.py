"""Prerequisite validator for legacy Keras skin cancer checker workspace.

Heuristic OpenCV scoring and `np.random.normal` pseudo-model perturbations were
removed so non-model calculations cannot masquerade as CNN inference.
"""

import os
import sys

import cv2


class LegacyWorkspaceChecker:
    def __init__(self):
        self.model_files = {
            "CNN": "11.keras",
            "MobileNet": "mobilenet.keras",
            "EfficientNet": "efficientnet.keras",
            "Inception": "inception.keras",
            "DenseNet": "desnet.keras",
        }
        self.existing_models = {}

    def check_system(self) -> bool:
        print("SKIN CANCER CHECKER - PREREQUISITE AUDIT")
        print("=" * 60)

        for name, file_path in self.model_files.items():
            if os.path.exists(file_path):
                file_size = os.path.getsize(file_path) / (1024 * 1024)
                self.existing_models[name] = file_size
                print(f"[OK] {name}: {file_path} ({file_size:.1f} MB)")
            else:
                print(f"[MISSING] {name}: {file_path} - NOT FOUND")

        test_image = "1.png"
        image_ok = False
        if os.path.exists(test_image):
            img = cv2.imread(test_image)
            if img is not None:
                height, width, _ = img.shape
                print(f"[OK] Test image loaded: {width}x{height} pixels")
                image_ok = True
            else:
                print(f"[ERROR] Could not decode {test_image}")
        else:
            print(f"[MISSING] Test image {test_image} not found.")

        return bool(self.existing_models) and image_ok


def main() -> int:
    checker = LegacyWorkspaceChecker()
    ready = checker.check_system()
    print("\nRandom/heuristic pseudo-predictions are disabled.")
    if not ready:
        print("Missing local .keras checkpoints or sample image. Use `working_real_predictor.py` "
              "with real Keras 3 checkpoints or `skin cancer deploy web page/server.py` for PyTorch inference.")
        return 1
    print("Files present; execute `working_real_predictor.py` or `cancer_checker_11keras.py` with TF >= 2.16.0.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
