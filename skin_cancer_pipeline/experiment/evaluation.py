"""Automated model evaluation, confusion matrices, and multi-metric reporting."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from skin_cancer_pipeline.logging_utils import get_logger


LOGGER = get_logger(__name__)


@dataclass
class EvaluationReport:
    """Structured classification evaluation report."""

    split_name: str
    num_samples: int
    classes: List[str]
    class_support: Dict[str, int]
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    roc_auc: Optional[float]
    average_loss: Optional[float]
    confusion_matrix: List[List[int]]
    classification_report: Dict[str, Any]
    inference_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return {
            "split_name": self.split_name,
            "num_samples": self.num_samples,
            "classes": self.classes,
            "class_support": self.class_support,
            "accuracy": self.accuracy,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "weighted_precision": self.weighted_precision,
            "weighted_recall": self.weighted_recall,
            "weighted_f1": self.weighted_f1,
            "roc_auc": self.roc_auc,
            "average_loss": self.average_loss,
            "confusion_matrix": self.confusion_matrix,
            "classification_report": self.classification_report,
            "inference_seconds": self.inference_seconds,
        }

    def save_json(self, path: str | Path) -> Path:
        """Persist report cleanly as UTF-8 JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    classes: Sequence[str],
    device: torch.device | str = "cpu",
    criterion: Optional[nn.Module] = None,
    split_name: str = "eval",
) -> EvaluationReport:
    """Run deterministic inference on a DataLoader and compute classification metrics."""
    dev = torch.device(device)
    model.eval()
    class_list = list(classes)
    num_classes = len(class_list)

    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[List[float]] = []
    running_loss = 0.0
    total_seen = 0

    start = time.perf_counter()
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(dev)
            targets = targets.to(dev)
            logits = model(inputs)
            if criterion is not None:
                loss = criterion(logits, targets)
                running_loss += float(loss.item()) * inputs.size(0)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            y_true.extend(targets.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            y_prob.extend(probs.cpu().tolist())
            total_seen += inputs.size(0)
    elapsed = time.perf_counter() - start

    if total_seen == 0:
        raise ValueError(f"Evaluation loader for split '{split_name}' yielded 0 samples")

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    m_prec, m_rec, m_f1, _ = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=list(range(num_classes)),
        average="macro",
        zero_division=0,
    )
    w_prec, w_rec, w_f1, _ = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=list(range(num_classes)),
        average="weighted",
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(num_classes))).tolist()
    report_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=list(range(num_classes)),
        target_names=class_list,
        output_dict=True,
        zero_division=0,
    )

    roc_auc: Optional[float] = None
    unique_labels = set(y_true)
    if len(unique_labels) >= 2 and num_classes >= 2:
        try:
            if num_classes == 2 and len(unique_labels) == 2:
                roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr[:, 1]))
            elif len(unique_labels) == num_classes:
                y_bin = label_binarize(y_true_arr, classes=list(range(num_classes)))
                roc_auc = float(roc_auc_score(y_bin, y_prob_arr, average="macro", multi_class="ovr"))
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Could not compute ROC-AUC on split '%s': %s", split_name, exc)

    support_counts = Counter(y_true)
    avg_loss = (running_loss / total_seen) if criterion is not None else None

    return EvaluationReport(
        split_name=split_name,
        num_samples=total_seen,
        classes=class_list,
        class_support={class_list[i]: support_counts.get(i, 0) for i in range(num_classes)},
        accuracy=acc,
        macro_precision=float(m_prec),
        macro_recall=float(m_rec),
        macro_f1=float(m_f1),
        weighted_precision=float(w_prec),
        weighted_recall=float(w_rec),
        weighted_f1=float(w_f1),
        roc_auc=roc_auc,
        average_loss=avg_loss,
        confusion_matrix=cm,
        classification_report=report_dict,
        inference_seconds=float(elapsed),
    )
