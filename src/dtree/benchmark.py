"""Benchmark the from-scratch tree against scikit-learn on identical splits.

Usage::

    python -m dtree.benchmark            # writes results/benchmark.csv and figures

For every dataset, random seed, test fraction and hyperparameter setting, both
implementations are trained and tested on *the same* split. (The 2024
coursework split the data differently for each implementation, which mixed
split-to-split noise into the comparison.)
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.tree import DecisionTreeClassifier as SklearnTree  # noqa: E402

from dtree.data import DATASETS  # noqa: E402
from dtree.metrics import accuracy, precision_recall_macro  # noqa: E402
from dtree.tree import DecisionTreeClassifier  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"
GRID = {
    "max_depth": [2, 3, 4, 5, 6, 8, 10],
    "min_samples_split": [2, 4, 6],
    "test_size": [0.3, 0.5],
}
SEEDS = range(10)


def run(seeds=SEEDS, grid=GRID) -> pd.DataFrame:
    rows = []
    for name, loader in DATASETS.items():
        X, y, _ = loader()
        for seed, test_size in itertools.product(seeds, grid["test_size"]):
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=test_size, stratify=y, random_state=seed
            )
            for depth, min_split in itertools.product(grid["max_depth"], grid["min_samples_split"]):
                for impl, model in (
                    ("custom", DecisionTreeClassifier(max_depth=depth, min_samples_split=min_split)),
                    (
                        "sklearn",
                        SklearnTree(max_depth=depth, min_samples_split=min_split, random_state=seed),
                    ),
                ):
                    start = time.perf_counter()
                    model.fit(X_tr, y_tr)
                    fit_ms = (time.perf_counter() - start) * 1000
                    pred = model.predict(X_te)
                    prec, rec = precision_recall_macro(y_te, pred)
                    rows.append(
                        {
                            "dataset": name,
                            "implementation": impl,
                            "seed": seed,
                            "test_size": test_size,
                            "max_depth": depth,
                            "min_samples_split": min_split,
                            "fit_ms": fit_ms,
                            "accuracy": accuracy(y_te, pred),
                            "precision": prec,
                            "recall": rec,
                            "depth_reached": model.get_depth(),
                            "n_leaves": model.get_n_leaves(),
                        }
                    )
    return pd.DataFrame(rows)


def paired_summary(results: pd.DataFrame) -> dict:
    """Paired comparison of custom vs scikit-learn accuracy, per dataset."""
    keys = ["dataset", "seed", "test_size", "max_depth", "min_samples_split"]
    wide = results.pivot_table(
        index=keys, columns="implementation", values=["accuracy", "fit_ms"]
    ).reset_index()
    summary = {}
    for name, group in wide.groupby("dataset"):
        diff = group[("accuracy", "custom")] - group[("accuracy", "sklearn")]
        test = stats.wilcoxon(diff) if np.any(diff != 0) else None
        summary[name] = {
            "runs": len(group),
            "mean_accuracy_custom": round(group[("accuracy", "custom")].mean(), 4),
            "mean_accuracy_sklearn": round(group[("accuracy", "sklearn")].mean(), 4),
            "identical_accuracy_share": round(float(np.mean(diff == 0)), 3),
            "wilcoxon_p": None if test is None else round(float(test.pvalue), 4),
            "median_fit_ms_custom": round(group[("fit_ms", "custom")].median(), 2),
            "median_fit_ms_sklearn": round(group[("fit_ms", "sklearn")].median(), 3),
        }
    return summary


def plot(results: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    colours = {"custom": "#7c3aed", "sklearn": "#f59e0b"}
    for ax, (name, group) in zip(axes, results.groupby("dataset"), strict=True):
        means = group.groupby(["implementation", "max_depth"])["accuracy"].agg(["mean", "std"]).reset_index()
        for impl, part in means.groupby("implementation"):
            ax.errorbar(
                part["max_depth"],
                part["mean"],
                yerr=part["std"],
                label=impl,
                color=colours[impl],
                marker="o",
                capsize=3,
            )
        ax.set_title(f"{name.title()}: test accuracy by max depth", loc="left")
        ax.set_xlabel("max_depth")
        ax.set_ylabel("accuracy (mean ± sd over splits)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "figures").mkdir(exist_ok=True)
    results = run()
    results.to_csv(RESULTS / "benchmark.csv", index=False)
    summary = paired_summary(results)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(results, RESULTS / "figures" / "accuracy_by_depth.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
