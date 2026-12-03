"""Classification metrics implemented without scikit-learn."""

from __future__ import annotations

import numpy as np


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def precision_recall_macro(y_true, y_pred) -> tuple[float, float]:
    """Macro-averaged precision and recall over the classes in ``y_true``.

    A class that is never predicted gets precision 0, matching scikit-learn's
    ``zero_division=0``.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    precisions, recalls = [], []
    for cls in np.unique(y_true):
        tp = np.sum((y_pred == cls) & (y_true == cls))
        predicted = np.sum(y_pred == cls)
        actual = np.sum(y_true == cls)
        precisions.append(tp / predicted if predicted else 0.0)
        recalls.append(tp / actual if actual else 0.0)
    return float(np.mean(precisions)), float(np.mean(recalls))
