from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import mlflow
import numpy as np
import pandas as pd
import pytest


def build_data():
    """Build ten 100-row frames of synthetic samples.

    Returns:
        list[pd.DataFrame]: One frame per file the fixtures will write, each
            with four float feature columns and two integer label columns.
    """
    rng = np.random.default_rng(42)
    data = []
    for _ in range(0, 10):
        a = rng.uniform(0, 100, size=100)
        b = rng.normal(0, 1, size=100)
        c = rng.uniform(-100, 100, size=100)
        d = rng.uniform(5, 10, size=100)
        # Integer-valued target, so tests exercise the label split without
        # relying on the float -> int64 cast.
        source = rng.integers(0, 2, size=100)
        extra = rng.integers(0, 3, size=100)

        df = pd.DataFrame(
            {"a": a, "b": b, "c": c, "d": d, "source": source, "extra": extra}
        )
        data.append(df)
    return data


@pytest.fixture
def create_data(tmp_path):
    """Write the synthetic frames as ten comma-separated ``.csv`` files.


    Args:
        tmp_path: pytest's per-test temporary directory.

    Returns:
        Path: The directory to hand to ``TabularDataset(path=...)``.
    """
    datapath = tmp_path / "data"
    datapath.mkdir()
    data = build_data()
    for i, df in enumerate(data):
        df.to_csv(Path(datapath) / f"{i}.csv", index=False)

    return datapath


@pytest.fixture
def create_string_label_data(tmp_path):
    """Write binary data whose domain labels still need numeric encoding."""
    datapath = tmp_path / "string-label-data"
    datapath.mkdir()
    label_names = {0: "agn", 1: "star"}
    for index, frame in enumerate(build_data()):
        frame = frame.copy()
        frame["source"] = frame["source"].map(label_names)
        frame.to_csv(datapath / f"{index}.csv", index=False)
    return datapath


@pytest.fixture
def create_data_nonstandard(tmp_path):
    """Write the same frames as tab-separated ``.tsv`` files wrapped in comments.

    Covers the non-default reader settings: a ``\\t`` separator, ``//`` comment
    markers before and after the data, and a suffix other than ``.dat``.

    Args:
        tmp_path: pytest's per-test temporary directory.

    Returns:
        Path: The directory to hand to ``TabularDataset(path=...)``.
    """
    datapath = tmp_path / "data"
    datapath.mkdir()
    data = build_data()
    for i, df in enumerate(data):
        with open(Path(datapath) / f"{i}.tsv", mode="x") as file:
            file.write("// comment below\n")
            file.write("\n")

        df.to_csv(Path(datapath) / f"{i}.tsv", sep="\t", mode="a")

        with open(Path(datapath) / f"{i}.tsv", mode="a") as file:
            file.write("// comment below")

    return datapath


@pytest.fixture(scope="session")
def tracking_uri(tmp_path_factory: pytest.TempPathFactory) -> str:
    """One MLflow SQLite database for the whole session.

    Creating a database runs MLflow's schema migrations, which takes seconds.
    Sharing one database and isolating the tests by experiment keeps the suite
    fast without letting tests see each other's runs.
    """
    database = tmp_path_factory.mktemp("mlflow") / "mlflow.db"
    return f"sqlite:///{database}"


@pytest.fixture
def mlflow_experiment(tracking_uri: str, tmp_path: Path) -> Iterator[str]:
    """Create a fresh MLflow experiment and return its name.

    The experiment is created up front with an artifact location in
    ``tmp_path``: ``mlflow.set_experiment`` then reuses it, instead of creating
    one whose artifacts land in ``./mlruns`` of the working directory.
    """
    mlflow.set_tracking_uri(tracking_uri)
    name = f"test-{uuid4().hex}"
    mlflow.create_experiment(name, artifact_location=(tmp_path / "artifacts").as_uri())
    yield name
    # A failing test can leave runs open; they would become the parent of
    # the next test's runs.
    while mlflow.active_run() is not None:
        mlflow.end_run()
