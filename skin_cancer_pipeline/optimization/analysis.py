"""Optimization benchmarking, sensitivity analysis, classification ablation, and SVG charts."""

from __future__ import annotations

from html import escape
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from skin_cancer_pipeline.experiment.config import ExperimentConfig
from skin_cancer_pipeline.experiment.trainer import run_experiment
from skin_cancer_pipeline.optimization.algorithms import (
    OptimizationRunResult,
    SUPPORTED_ALGORITHMS,
    run_optimizer,
)
from skin_cancer_pipeline.optimization.enhancement import (
    NUM_ENHANCEMENT_DIMS,
    PARAM_SPECS,
    decode_vector,
)
from skin_cancer_pipeline.optimization.fitness import ImageEnhancementObjective


CURVE_COLORS = (
    "#58a6ff",
    "#3fb950",
    "#f78166",
    "#d2a8ff",
    "#ffa657",
    "#79c0ff",
    "#ff7b72",
)


def render_convergence_svg(
    results: Sequence[OptimizationRunResult],
    out_path: str | Path,
    title: str = "Metaheuristic Optimization Convergence",
) -> Path:
    """Render actual recorded convergence histories cleanly as an SVG line chart."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    width, height = 820, 420
    pad_l, pad_r, pad_t, pad_b = 70, 220, 50, 55
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_vals = [v for res in results for v in res.convergence_history] or [0.0]
    y_min = min(all_vals)
    y_max = max(all_vals)
    span_y = max(1e-6, y_max - y_min)

    lines_svg: List[str] = []
    legend_svg: List[str] = []
    for idx, res in enumerate(results):
        color = CURVE_COLORS[idx % len(CURVE_COLORS)]
        vals = res.convergence_history or [res.best_fitness]
        n = max(1, len(vals))
        pts = []
        for step_idx, val in enumerate(vals):
            x = pad_l + (step_idx / max(1, n - 1)) * plot_w if n > 1 else pad_l + plot_w / 2.0
            y = pad_t + plot_h - ((val - y_min) / span_y) * plot_h
            pts.append(f"{x:.1f},{y:.1f}")
        lines_svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(pts)}"/>')

        ly = pad_t + 16 + idx * 24
        lx = pad_l + plot_w + 18
        legend_svg.append(
            f'<line x1="{lx}" y1="{ly}" x2="{lx + 18}" y2="{ly}" stroke="{color}" stroke-width="3"/>'
            f'<text x="{lx + 24}" y="{ly + 4}" fill="#c9d1d9" font-size="11" font-family="Segoe UI, Arial, sans-serif">{escape(res.algorithm)} ({res.best_fitness:.4f})</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#0d1117"/>
  <text x="{width / 2:.0f}" y="28" fill="#f0f6fc" font-size="15" font-family="Segoe UI, Arial, sans-serif" text-anchor="middle" font-weight="600">{escape(title)}</text>
  <rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#161b22" stroke="#30363d"/>
  {"".join(lines_svg)}
  {"".join(legend_svg)}
  <text x="{pad_l + plot_w / 2:.1f}" y="{height - 16}" fill="#8b949e" font-size="12" font-family="Segoe UI, Arial, sans-serif" text-anchor="middle">Generation (0..max_iter)</text>
</svg>
"""
    target.write_text(svg, encoding="utf-8")
    return target


def render_sensitivity_svg(
    entries: Sequence[Dict[str, Any]],
    out_path: str | Path,
    title: str = "1D Parameter Sensitivity Ranking (Fitness Range)",
) -> Path:
    """Render parameter sensitivity horizontal bars."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    bar_h, gap = 24, 10
    pad_l, pad_r, pad_t, pad_b = 150, 80, 50, 30
    width = 720
    height = pad_t + max(1, len(entries)) * (bar_h + gap) + pad_b
    chart_w = width - pad_l - pad_r
    max_rng = max((float(e["fitness_range"]) for e in entries), default=1e-6) or 1e-6

    bars: List[str] = []
    for idx, entry in enumerate(entries):
        y = pad_t + idx * (bar_h + gap)
        rng_val = float(entry["fitness_range"])
        w = max(2.0, (rng_val / max_rng) * chart_w)
        bars.append(
            f'<text x="{pad_l - 10}" y="{y + bar_h / 2 + 4:.1f}" fill="#c9d1d9" font-size="11" font-family="Segoe UI, Arial, sans-serif" text-anchor="end">{escape(str(entry["name"]))}</text>'
            f'<rect x="{pad_l}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="3" fill="#3fb950"/>'
            f'<text x="{pad_l + w + 8:.1f}" y="{y + bar_h / 2 + 4:.1f}" fill="#f0f6fc" font-size="11" font-family="Segoe UI, Arial, sans-serif">{rng_val:.4f}</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#0d1117"/>
  <text x="{width / 2:.0f}" y="28" fill="#f0f6fc" font-size="15" font-family="Segoe UI, Arial, sans-serif" text-anchor="middle" font-weight="600">{escape(title)}</text>
  {"".join(bars)}
</svg>
"""
    target.write_text(svg, encoding="utf-8")
    return target


def benchmark_optimizers(
    objective: ImageEnhancementObjective,
    out_dir: str | Path,
    algorithms: Sequence[str] = SUPPORTED_ALGORITHMS,
    pop_size: int = 6,
    max_iter: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run all selected individual & hybrid algorithms on identical initial population."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    shared_init = rng.random((pop_size, NUM_ENHANCEMENT_DIMS))

    results: List[OptimizationRunResult] = []
    for algo in algorithms:
        res = run_optimizer(
            algorithm=algo,
            objective_fn=objective.evaluate,
            pop_size=pop_size,
            max_iter=max_iter,
            seed=seed,
            initial_pop=shared_init,
        )
        res.save_json(target_dir / f"{algo}_result.json")
        results.append(res)

    results_sorted = sorted(results, key=lambda r: r.best_fitness, reverse=True)
    best_run = results_sorted[0]
    best_params_path = target_dir / "best_params.json"
    best_params_path.write_text(
        json.dumps(
            {
                "algorithm": best_run.algorithm,
                "best_fitness": best_run.best_fitness,
                "best_vector": best_run.best_vector,
                "best_params": best_run.best_params.to_dict(),
                "seed": seed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    conv_svg = render_convergence_svg(results_sorted, target_dir / "convergence_comparison.svg")
    summary = {
        "seed": seed,
        "pop_size": pop_size,
        "max_iter": max_iter,
        "num_images": len(objective.image_paths),
        "best_algorithm": best_run.algorithm,
        "best_fitness": best_run.best_fitness,
        "best_params_json": str(best_params_path),
        "convergence_svg": str(conv_svg),
        "leaderboard": [
            {
                "algorithm": r.algorithm,
                "best_fitness": r.best_fitness,
                "initial_best_fitness": r.initial_best_fitness,
                "fitness_gain": r.best_fitness - r.initial_best_fitness,
                "runtime_seconds": r.runtime_seconds,
                "eval_count": r.eval_count,
            }
            for r in results_sorted
        ],
    }
    (target_dir / "benchmark_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_parameter_sensitivity(
    objective: ImageEnhancementObjective,
    base_vector: Sequence[float],
    out_dir: str | Path,
    grid_points: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> Dict[str, Any]:
    """Perform one-at-a-time normalized sweep around `base_vector` to rank parameter impact."""
    base = np.clip(np.asarray(base_vector, dtype=np.float64), 0.0, 1.0)
    if base.shape != (NUM_ENHANCEMENT_DIMS,):
        raise ValueError(f"Expected vector of length {NUM_ENHANCEMENT_DIMS}, got {base.shape}")
    baseline_fit = objective.evaluate(base)

    entries: List[Dict[str, Any]] = []
    for spec in PARAM_SPECS:
        idx = int(spec["index"])
        samples: List[Dict[str, Any]] = []
        for g in grid_points:
            vec = base.copy()
            vec[idx] = float(g)
            fit = objective.evaluate(vec)
            decoded = decode_vector(vec).to_dict()[spec["name"]]
            samples.append(
                {
                    "normalized": float(g),
                    "decoded_value": decoded,
                    "fitness": float(fit),
                    "delta_from_baseline": float(fit - baseline_fit),
                }
            )
        fits = [s["fitness"] for s in samples]
        entries.append(
            {
                "name": spec["name"],
                "index": idx,
                "min_fitness": float(min(fits)),
                "max_fitness": float(max(fits)),
                "fitness_range": float(max(fits) - min(fits)),
                "samples": samples,
            }
        )

    entries.sort(key=lambda e: float(e["fitness_range"]), reverse=True)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    svg_path = render_sensitivity_svg(entries, target_dir / "parameter_sensitivity.svg")
    payload = {
        "baseline_fitness": float(baseline_fit),
        "grid_points": list(grid_points),
        "ranked_parameters": entries,
        "sensitivity_svg": str(svg_path),
    }
    (target_dir / "sensitivity_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_enhancement_ablation(
    base_config: ExperimentConfig,
    enhancement_params_json: str | Path,
    out_dir: str | Path,
) -> Dict[str, Any]:
    """Run controlled classification ablation: raw images vs. HPO-enhanced images on identical seed."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_dict = base_config.to_dict()
    raw_dict["experiment_name"] = f"{base_config.experiment_name}_raw"
    raw_dict["output_dir"] = str(target_dir)
    raw_dict["augmentation"]["enhancement_params_path"] = None
    raw_cfg = ExperimentConfig.from_dict(raw_dict)
    raw_res = run_experiment(raw_cfg)

    enh_dict = base_config.to_dict()
    enh_dict["experiment_name"] = f"{base_config.experiment_name}_enhanced"
    enh_dict["output_dir"] = str(target_dir)
    enh_dict["augmentation"]["enhancement_params_path"] = str(Path(enhancement_params_json).resolve())
    enh_cfg = ExperimentConfig.from_dict(enh_dict)
    enh_res = run_experiment(enh_cfg)

    raw_val = raw_res.val_report
    enh_val = enh_res.val_report
    payload = {
        "seed": base_config.seed,
        "architecture": base_config.model.architecture,
        "enhancement_params_json": str(Path(enhancement_params_json).resolve()),
        "raw": {
            "val_accuracy": raw_val["accuracy"],
            "val_macro_f1": raw_val["macro_f1"],
            "test_accuracy": raw_res.test_report["accuracy"] if raw_res.test_report else None,
            "metadata_path": str(raw_res.metadata_path),
        },
        "enhanced": {
            "val_accuracy": enh_val["accuracy"],
            "val_macro_f1": enh_val["macro_f1"],
            "test_accuracy": enh_res.test_report["accuracy"] if enh_res.test_report else None,
            "metadata_path": str(enh_res.metadata_path),
        },
        "delta": {
            "val_accuracy": float(enh_val["accuracy"]) - float(raw_val["accuracy"]),
            "val_macro_f1": float(enh_val["macro_f1"]) - float(raw_val["macro_f1"]),
            "test_accuracy": (
                float(enh_res.test_report["accuracy"]) - float(raw_res.test_report["accuracy"])
                if (raw_res.test_report and enh_res.test_report)
                else None
            ),
        },
    }
    (target_dir / "ablation_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
