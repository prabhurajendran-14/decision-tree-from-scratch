"""UCI Iris and Glass Identification datasets (bundled in ``data/``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"


def load_iris() -> tuple[np.ndarray, np.ndarray, list[str]]:
    names = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    df = pd.read_csv(DATA / "iris.data", header=None, names=[*names, "species"]).dropna()
    return df[names].to_numpy(), df["species"].to_numpy(), names


def load_glass() -> tuple[np.ndarray, np.ndarray, list[str]]:
    names = ["RI", "Na", "Mg", "Al", "Si", "K", "Ca", "Ba", "Fe"]
    df = pd.read_csv(DATA / "glass.data", header=None, names=["Id", *names, "Type"])
    return df[names].to_numpy(), df["Type"].to_numpy(), names


DATASETS = {"iris": load_iris, "glass": load_glass}
