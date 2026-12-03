import numpy as np
import pytest
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier as SklearnTree

from dtree import DecisionTreeClassifier
from dtree.data import load_glass, load_iris
from dtree.metrics import accuracy, precision_recall_macro
from dtree.tree import entropy, gini


@pytest.fixture(scope="module")
def iris_split():
    X, y, _ = load_iris()
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)


def test_impurity_functions():
    assert gini(np.array([1, 1, 1])) == 0
    assert gini(np.array([0, 1])) == pytest.approx(0.5)
    assert entropy(np.array([0, 1])) == pytest.approx(1.0)
    assert entropy(np.array([])) == 0


def test_fits_and_predicts_iris(iris_split):
    X_tr, X_te, y_tr, y_te = iris_split
    tree = DecisionTreeClassifier(max_depth=3).fit(X_tr, y_tr)
    pred = tree.predict(X_te)
    assert len(pred) == len(X_te)
    assert accuracy(y_te, pred) > 0.9
    prec, rec = precision_recall_macro(y_te, pred)
    assert prec > 0.9 and rec > 0.9


def test_root_split_matches_sklearn_gain():
    # Ties between features may be broken differently, but the best impurity
    # decrease at the root must be the same.
    for loader in (load_iris, load_glass):
        X, y, _ = loader()
        ours = DecisionTreeClassifier(max_depth=1).fit(X, y)
        theirs = SklearnTree(max_depth=1, random_state=0).fit(X, y).tree_
        n, left, right = theirs.n_node_samples[0], theirs.children_left[0], theirs.children_right[0]
        sk_gain = (
            theirs.impurity[0]
            - (
                theirs.n_node_samples[left] * theirs.impurity[left]
                + theirs.n_node_samples[right] * theirs.impurity[right]
            )
            / n
        )
        assert ours.root.gain == pytest.approx(sk_gain, abs=1e-9)


def test_predictions_mostly_agree_with_sklearn(iris_split):
    X_tr, X_te, y_tr, _ = iris_split
    ours = DecisionTreeClassifier(max_depth=4).fit(X_tr, y_tr).predict(X_te)
    theirs = SklearnTree(max_depth=4, random_state=0).fit(X_tr, y_tr).predict(X_te)
    assert np.mean(ours == theirs) >= 0.9


def test_pure_node_becomes_leaf_and_unseen_values_predict():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array(["a", "a", "b", "b"])
    tree = DecisionTreeClassifier(max_depth=10).fit(X, y)
    assert tree.get_depth() == 1 and tree.get_n_leaves() == 2
    assert list(tree.predict([[-5.0], [10.0]])) == ["a", "b"]


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_max_depth_is_respected(depth):
    X, y, _ = load_glass()
    assert DecisionTreeClassifier(max_depth=depth).fit(X, y).get_depth() <= depth


def test_min_samples_leaf_is_respected():
    X, y, _ = load_glass()
    tree = DecisionTreeClassifier(min_samples_leaf=10).fit(X, y)

    def smallest_leaf(node):
        if node.is_leaf:
            return node.n_samples
        return min(smallest_leaf(node.left), smallest_leaf(node.right))

    assert smallest_leaf(tree.root) >= 10


def test_single_row_prediction(iris_split):
    X_tr, X_te, y_tr, _ = iris_split
    tree = DecisionTreeClassifier(max_depth=3).fit(X_tr, y_tr)
    assert tree.predict(X_te[0]).shape == (1,)


@pytest.mark.parametrize(
    ("X", "y"),
    [(None, [1]), ([[1.0], [2.0]], [1]), ([[np.nan]], [1]), (np.empty((0, 2)), [])],
)
def test_invalid_input_raises(X, y):
    with pytest.raises(ValueError):
        DecisionTreeClassifier().fit(X, y)


def test_invalid_hyperparameters_raise():
    with pytest.raises(ValueError):
        DecisionTreeClassifier(criterion="mse")
    with pytest.raises(ValueError):
        DecisionTreeClassifier(max_depth=0)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        DecisionTreeClassifier().predict([[1.0]])


def test_export_text(iris_split):
    X_tr, _, y_tr, _ = iris_split
    text = (
        DecisionTreeClassifier(max_depth=2)
        .fit(X_tr, y_tr)
        .export_text(["sepal_length", "sepal_width", "petal_length", "petal_width"])
    )
    assert "petal" in text and "class:" in text


def test_benchmark_runs_on_a_tiny_grid():
    from dtree.benchmark import paired_summary, run

    results = run(seeds=[0], grid={"max_depth": [2], "min_samples_split": [2], "test_size": [0.3]})
    assert set(results["implementation"]) == {"custom", "sklearn"}
    assert set(paired_summary(results)) == {"iris", "glass"}
