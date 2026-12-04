"""Unit and integration tests for metaheuristic optimization, sensitivity, and ablation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from skin_cancer_pipeline.cli.optimize import main as optimize_cli
from skin_cancer_pipeline.exceptions import OptimizationError
from skin_cancer_pipeline.experiment.config import ExperimentConfig
from skin_cancer_pipeline.inference.preprocess import PreprocessConfig
from skin_cancer_pipeline.optimization import (
    EnhancementParams,
    ImageEnhancementObjective,
    NUM_ENHANCEMENT_DIMS,
    benchmark_optimizers,
    compute_image_quality_metrics,
    decode_vector,
    encode_params,
    enhance_image_array,
    run_enhancement_ablation,
    run_optimizer,
    run_parameter_sensitivity,
)


def _create_lesion_images(root: Path, per_class: int = 4) -> None:
    rng = np.random.default_rng(99)
    for idx, cls_name in enumerate(("benign", "malignant")):
        cls_dir = root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            arr = rng.integers(30 + idx * 40, 170 + idx * 40, size=(48, 48, 3), dtype=np.uint8)
            # Low-contrast patch so CLAHE/unsharp gains measurable entropy/contrast/edge deltas
            arr[12:36, 12:36] = np.clip(arr[12:36, 12:36] // 2 + 60, 0, 255).astype(np.uint8)
            Image.fromarray(arr, mode="RGB").save(cls_dir / f"img_{i:02d}.png")


class OptimizationSystemTests(unittest.TestCase):
    def test_encoding_decoding_and_deterministic_enhancement(self) -> None:
        vec = np.linspace(0.1, 0.9, NUM_ENHANCEMENT_DIMS)
        params = decode_vector(vec)
        reencoded = encode_params(params)
        self.assertEqual(reencoded.shape, (NUM_ENHANCEMENT_DIMS,))

        with self.assertRaises(OptimizationError):
            decode_vector([0.1, 0.2])

        img = np.full((32, 32, 3), 120, dtype=np.uint8)
        img[8:24, 8:24] = 180
        out1 = enhance_image_array(img, params, seed=42)
        out2 = enhance_image_array(img, params, seed=42)
        np.testing.assert_array_equal(out1, out2)
        ent, cont, edge = compute_image_quality_metrics(out1)
        self.assertGreater(ent, 0.0)
        self.assertGreater(cont, 0.0)
        self.assertGreater(edge, 0.0)

    def test_all_optimizers_benchmark_sensitivity_and_ablation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            _create_lesion_images(ds_dir, per_class=4)

            obj = ImageEnhancementObjective.from_directory(ds_dir, max_images=4, seed=42, eval_max_side=48)
            for algo in ("pso", "gwo", "woa", "ga", "hho", "hybrid_sequential", "hybrid_adaptive"):
                res = run_optimizer(algo, obj.evaluate, pop_size=4, max_iter=2, seed=42)
                self.assertGreaterEqual(res.best_fitness, res.initial_best_fitness)
                self.assertEqual(len(res.convergence_history), 3)
                self.assertGreater(res.runtime_seconds, 0.0)

            bench_dir = root / "bench"
            bench = benchmark_optimizers(obj, out_dir=bench_dir, pop_size=4, max_iter=2, seed=42)
            self.assertEqual(len(bench["leaderboard"]), 7)
            self.assertTrue((bench_dir / "convergence_comparison.svg").is_file())
            self.assertTrue((bench_dir / "best_params.json").is_file())

            best_vec = json.loads((bench_dir / "best_params.json").read_text(encoding="utf-8"))["best_vector"]
            sens_dir = root / "sens"
            sens = run_parameter_sensitivity(obj, base_vector=best_vec, out_dir=sens_dir, grid_points=(0.1, 0.5, 0.9))
            self.assertEqual(len(sens["ranked_parameters"]), NUM_ENHANCEMENT_DIMS)
            self.assertTrue((sens_dir / "parameter_sensitivity.svg").is_file())

            # Genuine raw vs. enhanced classification ablation using custom_cnn
            ablate_dir = root / "ablate"
            cfg = ExperimentConfig(experiment_name="ablate_cnn", output_dir=str(ablate_dir), seed=42, epochs=1)
            cfg.dataset.root_dir = str(ds_dir)
            cfg.dataset.batch_size = 2
            cfg.dataset.train_ratio = 0.5
            cfg.dataset.val_ratio = 0.25
            cfg.dataset.test_ratio = 0.25
            cfg.preprocess = PreprocessConfig(image_size=48, resize_size=56, mode="resize_crop")
            cfg.model.architecture = "custom_cnn"
            abl = run_enhancement_ablation(cfg, bench_dir / "best_params.json", out_dir=ablate_dir)
            self.assertTrue((ablate_dir / "ablation_results.json").is_file())
            self.assertIn("delta", abl)
            self.assertIsNotNone(abl["raw"]["test_accuracy"])
            self.assertIsNotNone(abl["enhanced"]["test_accuracy"])

            # CLI integration test
            cli_out = root / "cli_run"
            self.assertEqual(
                optimize_cli([
                    "run",
                    "--data-dir", str(ds_dir),
                    "--algorithm", "hybrid_adaptive",
                    "--pop-size", "4",
                    "--max-iter", "2",
                    "--out-dir", str(cli_out),
                ]),
                0,
            )
            self.assertTrue((cli_out / "hybrid_adaptive_result.json").is_file())
            self.assertTrue((cli_out / "convergence.svg").is_file())


if __name__ == "__main__":
    unittest.main()
