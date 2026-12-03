"""A CART-style decision tree classifier written from scratch with NumPy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Node:
    """A tree node. Leaves have ``value`` set; internal nodes have a split."""

    feature: int | None = None
    threshold: float | None = None
    left: Node | None = None
    right: Node | None = None
    gain: float = 0.0
    value: object | None = None
    n_samples: int = 0

    @property
    def is_leaf(self) -> bool:
        return self.left is None


def gini(y: np.ndarray) -> float:
    """Gini impurity: the chance two random draws from ``y`` have different labels."""
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return float(1.0 - np.sum(p**2))


def entropy(y: np.ndarray) -> float:
    """Shannon entropy of the label distribution, in bits."""
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


CRITERIA = {"gini": gini, "entropy": entropy}


class DecisionTreeClassifier:
    """Binary-split decision tree for classification.

    Parameters mirror scikit-learn's so the two can be compared like for like:
    ``max_depth``, ``min_samples_split``, ``min_samples_leaf`` and
    ``criterion`` (``"gini"`` or ``"entropy"``). Thresholds are midpoints
    between consecutive distinct feature values, as in scikit-learn.
    """

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        criterion: str = "gini",
    ):
        if criterion not in CRITERIA:
            raise ValueError(f"criterion must be one of {sorted(CRITERIA)}")
        if max_depth is not None and max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        if min_samples_split < 2 or min_samples_leaf < 1:
            raise ValueError("min_samples_split must be >= 2 and min_samples_leaf >= 1")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.root: Node | None = None
        self.n_features_: int | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, X, y) -> DecisionTreeClassifier:
        X, y = self._validate(X, y)
        self.n_features_ = X.shape[1]
        self._impurity = CRITERIA[self.criterion]
        self.root = self._grow(X, y, depth=0)
        return self

    def _validate(self, X, y):
        if X is None or y is None:
            raise ValueError("X and y must not be None")
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of rows")
        if len(X) == 0:
            raise ValueError("cannot fit on an empty dataset")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or infinite values")
        return X, y

    def _leaf(self, y: np.ndarray) -> Node:
        values, counts = np.unique(y, return_counts=True)
        return Node(value=values[np.argmax(counts)], n_samples=len(y))

    def _grow(self, X: np.ndarray, y: np.ndarray, depth: int) -> Node:
        stop = (
            (self.max_depth is not None and depth >= self.max_depth)
            or len(y) < self.min_samples_split
            or len(np.unique(y)) == 1  # already pure
        )
        if stop:
            return self._leaf(y)

        feature, threshold, gain = self._best_split(X, y)
        if feature is None:  # no split improves impurity
            return self._leaf(y)

        mask = X[:, feature] <= threshold
        return Node(
            feature=feature,
            threshold=threshold,
            gain=gain,
            n_samples=len(y),
            left=self._grow(X[mask], y[mask], depth + 1),
            right=self._grow(X[~mask], y[~mask], depth + 1),
        )

    def _best_split(self, X: np.ndarray, y: np.ndarray):
        parent = self._impurity(y)
        n = len(y)
        best = (None, None, 0.0)
        for feature in range(X.shape[1]):
            values = np.unique(X[:, feature])
            for threshold in (values[:-1] + values[1:]) / 2:
                mask = X[:, feature] <= threshold
                n_left = int(mask.sum())
                if n_left < self.min_samples_leaf or n - n_left < self.min_samples_leaf:
                    continue
                child = (n_left * self._impurity(y[mask]) + (n - n_left) * self._impurity(y[~mask])) / n
                gain = parent - child
                if gain > best[2] + 1e-12:
                    best = (feature, float(threshold), float(gain))
        return best

    # -------------------------------------------------------------- predict
    def predict(self, X) -> np.ndarray:
        if self.root is None:
            raise RuntimeError("call fit() before predict()")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != self.n_features_:
            raise ValueError(f"expected {self.n_features_} features, got {X.shape[1]}")
        return np.array([self._predict_one(x) for x in X])

    def _predict_one(self, x: np.ndarray):
        node = self.root
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.value

    # ------------------------------------------------------------ inspection
    def get_depth(self) -> int:
        def depth(node):
            return 0 if node.is_leaf else 1 + max(depth(node.left), depth(node.right))

        return depth(self.root)

    def get_n_leaves(self) -> int:
        def leaves(node):
            return 1 if node.is_leaf else leaves(node.left) + leaves(node.right)

        return leaves(self.root)

    def export_text(self, feature_names=None) -> str:
        """Readable text rendering of the tree, like ``sklearn.tree.export_text``."""
        names = feature_names or [f"x{i}" for i in range(self.n_features_)]
        lines: list[str] = []

        def walk(node, indent):
            pad = "|   " * indent
            if node.is_leaf:
                lines.append(f"{pad}|--- class: {node.value}")
                return
            lines.append(f"{pad}|--- {names[node.feature]} <= {node.threshold:.3f}")
            walk(node.left, indent + 1)
            lines.append(f"{pad}|--- {names[node.feature]} >  {node.threshold:.3f}")
            walk(node.right, indent + 1)

        walk(self.root, 0)
        return "\n".join(lines)
