"""Evaluation metrics: Accuracy, Macro-F1, Confusable-F1, ECE, NLL, Brier, TempScaling, Risk-Coverage."""

import time
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar


def accuracy_score(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    return float(np.mean(yt == yp)) if len(yt) > 0 else 0.0


def per_class_f1(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int = 77
) -> np.ndarray:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    f1s = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        tp = int(np.sum((yt == c) & (yp == c)))
        fp = int(np.sum((yt != c) & (yp == c)))
        fn = int(np.sum((yt == c) & (yp != c)))
        denom = 2 * tp + fp + fn
        f1s[c] = (2.0 * tp / denom) if denom > 0 else 0.0
    return f1s


def macro_f1_score(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int = 77
) -> float:
    return float(np.mean(per_class_f1(y_true, y_pred, num_classes)))


def subset_macro_f1(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_indices: Sequence[int],
    num_classes: int = 77,
) -> float:
    f1s = per_class_f1(y_true, y_pred, num_classes)
    return float(np.mean(f1s[list(class_indices)]))


def nll_score(probs: np.ndarray, y_true: Sequence[int]) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    p = np.clip(probs[np.arange(len(yt)), yt], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def brier_score(probs: np.ndarray, y_true: Sequence[int]) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(yt)), yt] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def expected_calibration_error(
    probs: np.ndarray, y_true: Sequence[int], n_bins: int = 15
) -> Tuple[float, List[Dict[str, float]]]:
    yt = np.asarray(y_true, dtype=np.int64)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == yt).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    bins_info: List[Dict[str, float]] = []

    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        mask = (confidences >= lo) & (confidences <= hi) if b == 0 else (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins_info.append(
                {
                    "bin_mid": round(float((lo + hi) / 2.0), 4),
                    "count": 0,
                    "avg_conf": 0.0,
                    "avg_acc": 0.0,
                }
            )
            continue
        avg_conf = float(np.mean(confidences[mask]))
        avg_acc = float(np.mean(accuracies[mask]))
        ece += (cnt / n) * abs(avg_acc - avg_conf)
        bins_info.append(
            {
                "bin_mid": round(float((lo + hi) / 2.0), 4),
                "count": cnt,
                "avg_conf": round(avg_conf, 4),
                "avg_acc": round(avg_acc, 4),
            }
        )
    return float(ece), bins_info


class TemperatureScaler:
    """Validation NLL-optimal post-hoc temperature scaling for probability calibration."""

    def __init__(self) -> None:
        self.temperature: float = 1.0

    @staticmethod
    def apply(log_probs: np.ndarray, temp: float) -> np.ndarray:
        scaled = log_probs / max(temp, 1e-4)
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        exp_v = np.exp(scaled)
        return exp_v / np.sum(exp_v, axis=1, keepdims=True)

    def fit(self, val_log_probs: np.ndarray, val_labels: Sequence[int]) -> float:
        yt = np.asarray(val_labels, dtype=np.int64)

        def _nll(t: float) -> float:
            p = self.apply(val_log_probs, t)
            chosen = np.clip(p[np.arange(len(yt)), yt], 1e-12, 1.0)
            return float(-np.mean(np.log(chosen)))

        res = minimize_scalar(_nll, bounds=(0.15, 6.0), method="bounded")
        self.temperature = float(res.x)
        return self.temperature

    def transform(self, log_probs: np.ndarray) -> np.ndarray:
        return self.apply(log_probs, self.temperature)


def risk_coverage_curve(
    probs: np.ndarray,
    y_true: Sequence[int],
    thresholds: Sequence[float] = (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98),
) -> List[Dict[str, float]]:
    """Compute selective accuracy vs coverage for System-1 -> System-2 routing."""
    yt = np.asarray(y_true, dtype=np.int64)
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == yt).astype(np.float64)
    rows: List[Dict[str, float]] = []
    for tau in thresholds:
        mask = confs >= tau
        cov = float(np.mean(mask))
        sel_acc = float(np.mean(correct[mask])) if np.any(mask) else 1.0
        rows.append(
            {
                "threshold": round(float(tau), 3),
                "coverage": round(cov, 4),
                "selective_acc": round(sel_acc, 4),
                "risk": round(1.0 - sel_acc, 4),
            }
        )
    return rows


def summarize_classification(
    name: str,
    probs: np.ndarray,
    y_true: Sequence[int],
    num_classes: int = 77,
    confusable_classes: Sequence[int] = (),
    n_bins: int = 15,
) -> Dict[str, object]:
    y_pred = np.argmax(probs, axis=1).tolist()
    ece, bins_info = expected_calibration_error(probs, y_true, n_bins=n_bins)
    out: Dict[str, object] = {
        "method": name,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(macro_f1_score(y_true, y_pred, num_classes), 4),
        "ece": round(ece, 4),
        "nll": round(nll_score(probs, y_true), 4),
        "brier": round(brier_score(probs, y_true), 4),
        "ece_bins": bins_info,
    }
    if confusable_classes:
        out["confusable_f1"] = round(
            subset_macro_f1(y_true, y_pred, confusable_classes, num_classes), 4
        )
    return out


def measure_latency_ms(fn: Callable[[], object], num_items: int) -> float:
    t0 = time.perf_counter()
    fn()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / max(num_items, 1)
