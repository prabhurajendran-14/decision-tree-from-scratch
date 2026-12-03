# Decision tree from scratch

[![CI](https://github.com/prabhurajendran-14/decision-tree-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/prabhurajendran-14/decision-tree-from-scratch/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/built%20with-NumPy-013243?logo=numpy&logoColor=white)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A CART-style decision tree classifier written in plain NumPy, then benchmarked against scikit-learn's `DecisionTreeClassifier` on the UCI **Iris** and **Glass Identification** datasets.

It started as coursework for SCC.461 *Programming for Data Scientists* on Lancaster University's MSc Data Science (January 2024). This version reworks it into a tested package with a fairer benchmark.

```python
from dtree import DecisionTreeClassifier
from dtree.data import load_iris

X, y, names = load_iris()
tree = DecisionTreeClassifier(max_depth=3, criterion="gini").fit(X, y)
print(tree.export_text(names))
```

```text
|--- petal_length <= 2.450
|   |--- class: Iris-setosa
|--- petal_length >  2.450
|   |--- petal_width <= 1.750
|   |   |--- petal_length <= 4.950
|   |   |   |--- class: Iris-versicolor
...
```

## What it implements

- **Splitting**: exhaustive search over every feature and every midpoint between neighbouring distinct values, scored by **Gini impurity** or **entropy**.
- **Stopping rules**: `max_depth`, `min_samples_split` and `min_samples_leaf`, plus stopping at pure nodes or when no split improves impurity.
- **Interface**: a scikit-learn-like `fit` / `predict`, input validation, `get_depth()`, `get_n_leaves()` and `export_text()`.
- **Metrics**: accuracy and macro precision/recall written from scratch in `dtree.metrics`.

## Benchmark

Both implementations are trained on **identical** stratified splits: 10 random seeds × 2 test sizes × 7 depths × 3 `min_samples_split` values, giving 420 paired runs per dataset.

<p align="center"><img src="results/figures/accuracy_by_depth.png" width="820" alt="Accuracy by max depth for both implementations"></p>

| Dataset | Mean accuracy (custom) | Mean accuracy (scikit-learn) | Runs with identical accuracy | Median fit time (custom / sklearn) |
| --- | --- | --- | --- | --- |
| Iris | 0.936 | 0.938 | 79% | 6.6 ms / 0.6 ms |
| Glass | 0.648 | 0.648 | 52% | 52 ms / 0.9 ms |

- **The trees are equivalent; they break ties differently.** A test confirms that the best impurity decrease at the root matches scikit-learn's exactly on both datasets. When two features split equally well, scikit-learn chooses at random while this implementation takes the first. That explains the runs that differ, and the small Iris gap (0.2 percentage points; Wilcoxon p = 0.0005 over 420 paired runs). On Glass there is no difference (p = 0.87).
- **Speed** is where scikit-learn's Cython implementation wins: it is about 10–60× faster, as expected for a pure-Python split search.

Raw results are in [`results/benchmark.csv`](results/benchmark.csv) and the summary is in [`results/summary.json`](results/summary.json).

## Changes since the 2024 coursework

- **Fairer comparison.** The original split the data with a hand-written function for the custom tree but with `sklearn.model_selection.train_test_split` for scikit-learn. The two models were tested on different data, which mixed split noise into the comparison. Now both use the same split, repeated over 10 seeds.
- **Bug fix: empty leaves.** Nodes kept splitting after becoming pure. That could create an empty child whose prediction was `None`, crashing `predict` for some unseen values. Pure nodes now become leaves, and splits must reduce impurity.
- **Unused parameters wired up.** `min_samples_leaf` was accepted but ignored. Thresholds are now midpoints, as in scikit-learn, and entropy is available as a criterion.
- **Tests that run.** The original test file referenced undefined data and helpers. The suite now has 18 passing tests: impurity maths, scikit-learn agreement, stopping rules, input validation and the benchmark. CI runs them on Python 3.10–3.13.

The original R analysis (graphs, t-tests and regression of accuracy on depth) is kept in [`analysis/coursework_2024/`](analysis/coursework_2024/) along with the results files it read.

## Run it

```bash
uv sync --group dev
uv run pytest                    # tests
uv run python -m dtree.benchmark # results/benchmark.csv, summary.json, figure (~30 s)
```

## Data

The data comes from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/) (CC BY 4.0) and is included in [`data/`](data/) with its original `.names` descriptions:

- Iris (Fisher, 1936)
- Glass Identification (German, 1987)
