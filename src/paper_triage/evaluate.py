"""Classification metrics with bootstrap confidence intervals.

Formulas (K classes, per class k: TP_k, FP_k, FN_k):
    precision_k = TP_k / (TP_k + FP_k)
    recall_k    = TP_k / (TP_k + FN_k)
    F1_k        = 2 * precision_k * recall_k / (precision_k + recall_k)
    macro-F1    = mean_k F1_k               (every class counts equally)
    accuracy    = sum_k TP_k / N
    log loss    = -(1/N) * sum_i log p_i[y_i]
    ROC-AUC     = one-vs-rest AUC per class, macro-averaged
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)


@dataclass
class EvalResult:
    metrics: dict[str, float]
    per_class: dict[str, dict[str, float]]
    confusion: list[list[int]]
    labels: list[str]


def bootstrap_ci(
    y_true: NDArray[np.int_],
    y_pred: NDArray[np.int_],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap: resample the test set with replacement n_boot times."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    acc, f1 = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        acc[b] = accuracy_score(y_true[idx], y_pred[idx])
        f1[b] = f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "accuracy": (float(np.percentile(acc, lo)), float(np.percentile(acc, hi))),
        "macro_f1": (float(np.percentile(f1, lo)), float(np.percentile(f1, hi))),
    }


def evaluate(
    y_true: NDArray[np.int_],
    proba: NDArray[np.float64],
    labels: list[str],
    n_boot: int = 1000,
) -> EvalResult:
    proba = proba / proba.sum(axis=1, keepdims=True)  # float32 softmax may sum to 1 +- 1e-7
    y_pred = proba.argmax(axis=1)
    k = len(labels)
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(k)), average=None, zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(np.mean(f)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "log_loss": float(log_loss(y_true, proba, labels=list(range(k)))),
        "n": float(len(y_true)),
    }
    present = np.unique(y_true)
    if len(present) == k == 2:
        metrics["roc_auc_ovr_macro"] = float(roc_auc_score(y_true, proba[:, 1]))
    elif len(present) == k:
        metrics["roc_auc_ovr_macro"] = float(
            roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
        )
    ci = bootstrap_ci(y_true, y_pred, n_boot=n_boot)
    for name, (lo, hi) in ci.items():
        metrics[f"{name}_ci_low"] = lo
        metrics[f"{name}_ci_high"] = hi
    per_class = {
        labels[i]: {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": float(support[i]),
        }
        for i in range(k)
    }
    cm = confusion_matrix(y_true, y_pred, labels=list(range(k))).tolist()
    return EvalResult(metrics=metrics, per_class=per_class, confusion=cm, labels=labels)
