"""CLI entrypoint for metaheuristic enhancement HPO, benchmarking, sensitivity, and ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

from skin_cancer_pipeline.experiment.config import ExperimentConfig
from skin_cancer_pipeline.logging_utils import configure_logging
from skin_cancer_pipeline.optimization.algorithms import SUPPORTED_ALGORITHMS, run_optimizer
from skin_cancer_pipeline.optimization.analysis import (
    benchmark_optimizers,
    render_convergence_svg,
    run_enhancement_ablation,
    run_parameter_sensitivity,
)
from skin_cancer_pipeline.optimization.enhancement import EnhancementParams, enhance_directory
from skin_cancer_pipeline.optimization.fitness import ImageEnhancementObjective


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scc-optimize",
        description="Metaheuristic image enhancement optimization, benchmarking, and ablation CLI.",
    )
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a single optimizer or hybrid controller on an image folder.")
    p_run.add_argument("--data-dir", required=True)
    p_run.add_argument("--algorithm", default="hybrid_adaptive", choices=SUPPORTED_ALGORITHMS)
    p_run.add_argument("--pop-size", type=int, default=6)
    p_run.add_argument("--max-iter", type=int, default=5)
    p_run.add_argument("--max-images", type=int, default=50)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--out-dir", default="outputs/optimization/run")

    p_bench = sub.add_parser("benchmark", help="Benchmark individual + hybrid optimizers cleanly.")
    p_bench.add_argument("--data-dir", required=True)
    p_bench.add_argument("--pop-size", type=int, default=6)
    p_bench.add_argument("--max-iter", type=int, default=5)
    p_bench.add_argument("--max-images", type=int, default=50)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--out-dir", default="outputs/optimization/benchmark")

    p_sens = sub.add_parser("sensitivity", help="Run 1D parameter sensitivity sweep around best vector.")
    p_sens.add_argument("--data-dir", required=True)
    p_sens.add_argument("--params-json", required=True)
    p_sens.add_argument("--max-images", type=int, default=50)
    p_sens.add_argument("--out-dir", default="outputs/optimization/sensitivity")

    p_enh = sub.add_parser("enhance", help="Apply saved EnhancementParams JSON to an image directory.")
    p_enh.add_argument("--source-dir", required=True)
    p_enh.add_argument("--output-dir", required=True)
    p_enh.add_argument("--params-json", required=True)
    p_enh.add_argument("--seed", type=int, default=42)

    p_abl = sub.add_parser("ablate", help="Run controlled raw vs. enhanced classification ablation.")
    p_abl.add_argument("--dataset-dir", required=True)
    p_abl.add_argument("--params-json", required=True)
    p_abl.add_argument("--arch", default="custom_cnn")
    p_abl.add_argument("--epochs", type=int, default=2)
    p_abl.add_argument("--seed", type=int, default=42)
    p_abl.add_argument("--out-dir", default="outputs/optimization/ablation")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)

    if args.command == "run":
        obj = ImageEnhancementObjective.from_directory(args.data_dir, max_images=args.max_images, seed=args.seed)
        res = run_optimizer(
            algorithm=args.algorithm,
            objective_fn=obj.evaluate,
            pop_size=args.pop_size,
            max_iter=args.max_iter,
            seed=args.seed,
        )
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        res.save_json(out / f"{args.algorithm}_result.json")
        render_convergence_svg([res], out / "convergence.svg")
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "benchmark":
        obj = ImageEnhancementObjective.from_directory(args.data_dir, max_images=args.max_images, seed=args.seed)
        summary = benchmark_optimizers(
            objective=obj,
            out_dir=args.out_dir,
            pop_size=args.pop_size,
            max_iter=args.max_iter,
            seed=args.seed,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "sensitivity":
        obj = ImageEnhancementObjective.from_directory(args.data_dir, max_images=args.max_images)
        raw = json.loads(Path(args.params_json).read_text(encoding="utf-8"))
        if "best_vector" in raw:
            vec = raw["best_vector"]
        else:
            from skin_cancer_pipeline.optimization.enhancement import encode_params

            vec = encode_params(EnhancementParams.from_dict(raw.get("best_params", raw))).tolist()
        payload = run_parameter_sensitivity(obj, base_vector=vec, out_dir=args.out_dir)
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "enhance":
        raw = json.loads(Path(args.params_json).read_text(encoding="utf-8"))
        params = EnhancementParams.from_dict(raw.get("best_params", raw))
        count = enhance_directory(args.source_dir, args.output_dir, params=params, seed=args.seed)
        print(json.dumps({"enhanced_images": count, "output_dir": args.output_dir}, indent=2))
        return 0

    if args.command == "ablate":
        cfg = ExperimentConfig()
        cfg.dataset.root_dir = args.dataset_dir
        cfg.model.architecture = args.arch
        cfg.epochs = args.epochs
        cfg.seed = args.seed
        payload = run_enhancement_ablation(cfg, args.params_json, out_dir=args.out_dir)
        print(json.dumps(payload, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
