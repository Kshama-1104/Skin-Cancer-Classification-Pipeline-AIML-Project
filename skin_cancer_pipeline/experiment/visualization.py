"""Pure-Python SVG experiment visualization and cross-run comparison utilities."""

from __future__ import annotations

from html import escape
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence


def render_training_curves_svg(
    history: Sequence[Dict[str, Any]],
    out_path: str | Path,
    title: str = "Training and Validation Curves",
) -> Path:
    """Render loss and accuracy curves cleanly as a standalone SVG chart."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    width, height = 820, 360
    pad_l, pad_r, pad_t, pad_b = 60, 30, 50, 50
    panel_w = (width - pad_l - pad_r - 50) // 2
    panel_h = height - pad_t - pad_b

    epochs = [int(item.get("epoch", idx + 1)) for idx, item in enumerate(history)] or [1]
    train_loss = [float(item.get("train_loss", 0.0)) for item in history] or [0.0]
    val_loss = [float(item.get("val_loss", 0.0)) for item in history] or [0.0]
    train_acc = [float(item.get("train_accuracy", 0.0)) * 100.0 for item in history] or [0.0]
    val_acc = [float(item.get("val_accuracy", 0.0)) * 100.0 for item in history] or [0.0]

    def _polyline(vals: List[float], x_offset: int, y_min: float, y_max: float, color: str) -> str:
        n = max(1, len(vals))
        span_y = max(1e-6, y_max - y_min)
        pts = []
        for idx, v in enumerate(vals):
            x = x_offset + (idx / max(1, n - 1)) * panel_w if n > 1 else x_offset + panel_w / 2.0
            y = pad_t + panel_h - ((v - y_min) / span_y) * panel_h
            pts.append(f"{x:.1f},{y:.1f}")
        return f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(pts)}"/>'

    max_loss = max(max(train_loss), max(val_loss), 0.1)
    min_loss = min(min(train_loss), min(val_loss), 0.0)
    loss_panel_x = pad_l
    acc_panel_x = pad_l + panel_w + 50

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#0d1117"/>
  <text x="{width / 2:.0f}" y="28" fill="#f0f6fc" font-size="16" font-family="Segoe UI, Arial, sans-serif" text-anchor="middle" font-weight="600">{escape(title)}</text>
  <rect x="{loss_panel_x}" y="{pad_t}" width="{panel_w}" height="{panel_h}" fill="#161b22" stroke="#30363d"/>
  <rect x="{acc_panel_x}" y="{pad_t}" width="{panel_w}" height="{panel_h}" fill="#161b22" stroke="#30363d"/>
  <text x="{loss_panel_x + panel_w / 2:.0f}" y="{pad_t - 10}" fill="#c9d1d9" font-size="12" font-family="Segoe UI, Arial, sans-serif" text-anchor="middle">Loss (Epochs 1-{max(epochs)})</text>
  <text x="{acc_panel_x + panel_w / 2:.0f}" y="{pad_t - 10}" fill="#c9d1d9" font-size="12" font-family="Segoe UI, Arial, sans-serif" text-anchor="middle">Accuracy % (0-100)</text>
  {_polyline(train_loss, loss_panel_x, min_loss, max_loss, "#58a6ff")}
  {_polyline(val_loss, loss_panel_x, min_loss, max_loss, "#f78166")}
  {_polyline(train_acc, acc_panel_x, 0.0, 100.0, "#58a6ff")}
  {_polyline(val_acc, acc_panel_x, 0.0, 100.0, "#3fb950")}
  <text x="{pad_l}" y="{height - 16}" fill="#58a6ff" font-size="12" font-family="Segoe UI, Arial, sans-serif">Train</text>
  <text x="{pad_l + 60}" y="{height - 16}" fill="#f78166" font-size="12" font-family="Segoe UI, Arial, sans-serif">Val Loss</text>
  <text x="{pad_l + 130}" y="{height - 16}" fill="#3fb950" font-size="12" font-family="Segoe UI, Arial, sans-serif">Val Acc</text>
</svg>
"""
    target.write_text(svg, encoding="utf-8")
    return target


def render_confusion_matrix_svg(
    matrix: Sequence[Sequence[int]],
    classes: Sequence[str],
    out_path: str | Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Render a confusion matrix heatmap as a standalone SVG."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    n = max(1, len(classes))
    cell = max(44, min(72, 360 // n))
    margin_l, margin_t, margin_r, margin_b = 140, 70, 40, 90
    width = margin_l + n * cell + margin_r
    height = margin_t + n * cell + margin_b
    max_val = max((v for row in matrix for v in row), default=1) or 1

    cells_svg: List[str] = []
    for i, row in enumerate(matrix):
        for j, val in enumerate(row):
            ratio = val / max_val
            # Clean slate-blue intensity scale
            r = int(22 + (35 * (1 - ratio)))
            g = int(45 + 145 * ratio)
            b = int(75 + 170 * ratio)
            x = margin_l + j * cell
            y = margin_t + i * cell
            cells_svg.append(
                f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="rgb({r},{g},{b})" stroke="#30363d"/>'
                f'<text x="{x + cell / 2:.1f}" y="{y + cell / 2 + 5:.1f}" fill="#ffffff" font-size="13" font-family="Segoe UI, Arial, sans-serif" text-anchor="middle">{val}</text>'
            )
    labels_svg: List[str] = []
    for idx, cls_name in enumerate(classes):
        short = cls_name[:12]
        y_pos = margin_t + idx * cell + cell / 2 + 4
        x_pos = margin_l + idx * cell + cell / 2
        labels_svg.append(
            f'<text x="{margin_l - 10}" y="{y_pos:.1f}" fill="#c9d1d9" font-size="11" font-family="Segoe UI, Arial, sans-serif" text-anchor="end">{escape(short)}</text>'
            f'<text x="{x_pos:.1f}" y="{margin_t + n * cell + 20}" fill="#c9d1d9" font-size="11" font-family="Segoe UI, Arial, sans-serif" text-anchor="middle">{escape(short)}</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#0d1117"/>
  <text x="{width / 2:.0f}" y="30" fill="#f0f6fc" font-size="15" font-family="Segoe UI, Arial, sans-serif" text-anchor="middle" font-weight="600">{escape(title)}</text>
  {"".join(cells_svg)}
  {"".join(labels_svg)}
  <text x="{margin_l + (n * cell) / 2:.1f}" y="{height - 20}" fill="#8b949e" font-size="12" font-family="Segoe UI, Arial, sans-serif" text-anchor="middle">Predicted Class</text>
</svg>
"""
    target.write_text(svg, encoding="utf-8")
    return target


def render_model_comparison_svg(
    runs: Sequence[Dict[str, Any]],
    out_path: str | Path,
    title: str = "Experiment Comparison (Validation / Test Accuracy)",
) -> Path:
    """Render horizontal comparison bars across completed experiment summaries."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    bar_h = 30
    gap = 14
    pad_l, pad_r, pad_t, pad_b = 220, 70, 55, 30
    count = max(1, len(runs))
    width = 780
    height = pad_t + count * (bar_h + gap) + pad_b
    chart_w = width - pad_l - pad_r

    bars: List[str] = []
    for idx, run in enumerate(runs):
        y = pad_t + idx * (bar_h + gap)
        label = str(run.get("experiment_name", run.get("architecture", f"run_{idx + 1}")))[:28]
        acc = float(run.get("best_val_accuracy", run.get("accuracy", 0.0)))
        bar_w = max(2.0, min(1.0, acc) * chart_w)
        bars.append(
            f'<text x="{pad_l - 12}" y="{y + bar_h / 2 + 4:.1f}" fill="#c9d1d9" font-size="12" font-family="Segoe UI, Arial, sans-serif" text-anchor="end">{escape(label)}</text>'
            f'<rect x="{pad_l}" y="{y}" width="{chart_w}" height="{bar_h}" rx="4" fill="#161b22" stroke="#30363d"/>'
            f'<rect x="{pad_l}" y="{y}" width="{bar_w:.1f}" height="{bar_h}" rx="4" fill="#2f81f7"/>'
            f'<text x="{pad_l + bar_w + 8:.1f}" y="{y + bar_h / 2 + 4:.1f}" fill="#f0f6fc" font-size="12" font-family="Segoe UI, Arial, sans-serif">{acc * 100:.2f}%</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#0d1117"/>
  <text x="{width / 2:.0f}" y="30" fill="#f0f6fc" font-size="15" font-family="Segoe UI, Arial, sans-serif" text-anchor="middle" font-weight="600">{escape(title)}</text>
  {"".join(bars)}
</svg>
"""
    target.write_text(svg, encoding="utf-8")
    return target


def compare_experiment_runs(
    experiments_root: str | Path,
    out_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Aggregate saved `metadata.json` files from an experiment directory and render comparison outputs."""
    root = Path(experiments_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Experiments directory not found: {root}")

    runs: List[Dict[str, Any]] = []
    for meta_file in sorted(root.rglob("metadata.json")):
        payload = json.loads(meta_file.read_text(encoding="utf-8"))
        val_eval = payload.get("val_evaluation") or {}
        test_eval = payload.get("test_evaluation") or {}
        runs.append(
            {
                "experiment_name": payload.get("experiment_name", meta_file.parent.name),
                "architecture": payload.get("architecture"),
                "optimizer": payload.get("optimizer"),
                "num_classes": payload.get("num_classes"),
                "best_epoch": payload.get("best_epoch"),
                "best_val_accuracy": float(val_eval.get("accuracy", payload.get("best_val_accuracy", 0.0))),
                "best_val_macro_f1": float(val_eval.get("macro_f1", 0.0)),
                "best_val_roc_auc": val_eval.get("roc_auc"),
                "test_accuracy": test_eval.get("accuracy"),
                "test_macro_f1": test_eval.get("macro_f1"),
                "elapsed_seconds": payload.get("elapsed_seconds"),
                "metadata_path": str(meta_file),
            }
        )

    runs.sort(key=lambda r: float(r.get("best_val_accuracy", 0.0)), reverse=True)
    target_dir = Path(out_dir) if out_dir is not None else root
    target_dir.mkdir(parents=True, exist_ok=True)
    summary_path = target_dir / "comparison_summary.json"
    svg_path = render_model_comparison_svg(runs, target_dir / "model_comparison.svg")
    result = {
        "num_runs": len(runs),
        "runs": runs,
        "summary_json": str(summary_path),
        "comparison_svg": str(svg_path),
    }
    summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
