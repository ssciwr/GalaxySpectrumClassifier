import json
import math
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import mlflow
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
import skops.io
import torch
import yaml
from hypothesis import given
from hypothesis import strategies as st
from matplotlib.figure import Figure
from mlflow.artifacts import download_artifacts
from mlflow.entities import Run
from mlflow.exceptions import MlflowException
from pandas.testing import assert_frame_equal
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from GalaxySpectrumClassifier.mlflow_support import (
    ExperimentLogger,
    clean_metrics,
)

RUN_NAME = "study"


def make_run(
    experiment_name: str,
    start_time: int,
    status: str = "FINISHED",
    run_name: str = RUN_NAME,
    params: dict[str, str] | None = None,
) -> str:
    """Create a terminated run and return its id.

    The start time is set explicitly: runs created right after each other can
    share a millisecond, which would make "newest" ambiguous.
    """
    client = mlflow.MlflowClient()
    experiment_id = client.get_experiment_by_name(experiment_name).experiment_id
    run = client.create_run(experiment_id, start_time=start_time, run_name=run_name)
    for key, value in (params or {}).items():
        client.log_param(run.info.run_id, key, value)
    client.set_terminated(run.info.run_id, status=status)
    return run.info.run_id


# --- clean_metrics ---


metric_values = st.one_of(
    st.floats(),
    st.integers(-(10**6), 10**6),
    st.none(),
    st.just("text"),
    st.lists(st.floats()),
)


def is_finite_number(value: object) -> bool:
    return isinstance(value, int | float) and math.isfinite(value)


@given(metrics=st.dictionaries(st.text(), metric_values))
def test_clean_metrics_keeps_exactly_the_finite_numbers(metrics: dict) -> None:
    cleaned = clean_metrics(metrics)

    assert cleaned == {k: v for k, v in metrics.items() if is_finite_number(v)}
    assert all(type(v) is float for v in cleaned.values())


# --- shared inputs ---


@pytest.fixture(scope="module")
def other_tracking_uri(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A second database, to tell it apart from the configured one."""
    database = tmp_path_factory.mktemp("mlflow_other") / "mlflow.db"
    return f"sqlite:///{database}"


# --- ExperimentLogger ---


@pytest.fixture
def experiment(mlflow_experiment: str, tracking_uri: str) -> ExperimentLogger:
    """A logger on the fresh experiment of this test."""
    return ExperimentLogger(
        mlflow_experiment, "file:///unused", tracking_uri=tracking_uri
    )


@pytest.fixture
def other_experiment(tracking_uri: str, tmp_path: Path) -> ExperimentLogger:
    """A second experiment, for what must not cross experiments."""
    return ExperimentLogger(
        f"test-{uuid4().hex}", tmp_path.as_uri(), tracking_uri=tracking_uri
    )


@pytest.fixture
def parent_run_id(experiment: ExperimentLogger) -> Iterator[str]:
    """Keep a parent run active for the duration of a test."""
    with experiment.start_run("sweep") as run:
        yield run.info.run_id


def child_runs(parent_id: str) -> list[Run]:
    """Return the runs nested under a parent run."""
    client = mlflow.MlflowClient()
    experiment_id = client.get_run(parent_id).info.experiment_id
    return list(
        client.search_runs(
            [experiment_id], filter_string=f"tags.mlflow.parentRunId = '{parent_id}'"
        )
    )


# --- creation ---


def test_constructor_creates_the_experiment_and_selects_its_database(
    tracking_uri: str, other_tracking_uri: str, tmp_path: Path
) -> None:
    mlflow.set_tracking_uri(other_tracking_uri)
    name = f"test-{uuid4().hex}"
    location = (tmp_path / "artifacts").as_uri()

    experiment = ExperimentLogger(name, location, tracking_uri=tracking_uri)

    assert mlflow.get_tracking_uri() == tracking_uri
    stored = mlflow.get_experiment(experiment.experiment_id)
    assert stored.name == experiment.name == name
    assert stored.artifact_location == location


def test_constructor_reuses_an_experiment_and_keeps_its_location(
    mlflow_experiment: str, tracking_uri: str, tmp_path: Path
) -> None:
    existing = mlflow.get_experiment_by_name(mlflow_experiment)

    experiment = ExperimentLogger(
        mlflow_experiment, tmp_path.as_uri(), tracking_uri=tracking_uri
    )

    assert experiment.experiment_id == existing.experiment_id
    stored = mlflow.get_experiment(experiment.experiment_id)
    assert stored.artifact_location == existing.artifact_location


def test_constructor_raises_mlflow_errors(tracking_uri: str, tmp_path: Path) -> None:
    with pytest.raises(MlflowException):
        ExperimentLogger("", tmp_path.as_uri(), tracking_uri=tracking_uri)


def test_start_run_opens_a_named_run_in_the_experiment(
    experiment: ExperimentLogger,
) -> None:
    with experiment.start_run("sweep") as run:
        assert mlflow.active_run().info.run_id == run.info.run_id

    stored = mlflow.get_run(run.info.run_id)
    assert stored.info.experiment_id == experiment.experiment_id
    assert stored.info.run_name == "sweep"
    assert stored.info.status == "FINISHED"


def test_nested_run_is_a_child_in_the_same_experiment(
    experiment: ExperimentLogger, parent_run_id: str
) -> None:
    with experiment.start_run("trial", nested=True) as run:
        pass

    [child] = child_runs(parent_run_id)
    assert child.info.run_id == run.info.run_id
    assert child.info.run_name == "trial"
    assert child.info.experiment_id == experiment.experiment_id


def test_nested_run_requires_an_open_run(experiment: ExperimentLogger) -> None:
    with pytest.raises(RuntimeError, match=experiment.name):
        experiment.start_run("trial", nested=True)

    assert mlflow.active_run() is None
    assert mlflow.search_runs(experiment_names=[experiment.name]).empty


def test_nested_run_rejects_a_parent_of_another_experiment(
    experiment: ExperimentLogger, other_experiment: ExperimentLogger
) -> None:
    with other_experiment.start_run("sweep") as parent:
        with pytest.raises(RuntimeError, match=experiment.name):
            experiment.start_run("trial", nested=True)

        assert child_runs(parent.info.run_id) == []


# --- logging child runs ---


def test_logs_a_named_child_of_the_active_run(
    experiment: ExperimentLogger, parent_run_id: str
) -> None:
    run_id = experiment(
        "rbf · 3 components",
        params={"kernel": "rbf", "n_components": 3},
        metrics={"accuracy": 0.75},
        artifacts={},
    )

    [child] = child_runs(parent_run_id)
    assert child.info.run_id == run_id
    assert child.info.run_name == "rbf · 3 components"
    assert child.info.status == "FINISHED"
    assert child.data.params == {"kernel": "rbf", "n_components": "3"}
    assert child.data.metrics == {"accuracy": 0.75}
    assert mlflow.active_run().info.run_id == parent_run_id


def test_tables_read_back_unchanged(
    experiment: ExperimentLogger, parent_run_id: str, tmp_path: Path
) -> None:
    table = pd.DataFrame(
        {"value": [0.1, -2.5], "source": [0, 1]}, index=pd.Index([7, 3], name="row")
    )

    run_id = experiment(
        "child",
        params={},
        metrics={},
        artifacts={"table.parquet": table, "table.csv": table},
    )

    parquet = download_artifacts(
        run_id=run_id, artifact_path="table.parquet", dst_path=str(tmp_path)
    )
    csv = download_artifacts(
        run_id=run_id, artifact_path="table.csv", dst_path=str(tmp_path)
    )
    assert_frame_equal(pd.read_parquet(parquet), table, check_exact=True)
    assert_frame_equal(pd.read_csv(csv, index_col="row"), table, check_exact=True)


@pytest.mark.parametrize("name", ["table.csv", "table.parquet"])
@pytest.mark.parametrize(
    "table",
    [pd.DataFrame({"value": []}), pd.DataFrame(index=[0])],
    ids=["no rows", "no columns"],
)
def test_empty_table_fails_before_a_run_exists(
    experiment: ExperimentLogger,
    parent_run_id: str,
    name: str,
    table: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match=name):
        experiment(
            "child", params={}, metrics={}, artifacts={"data.json": {}, name: table}
        )

    assert child_runs(parent_run_id) == []


def test_dicts_read_back_unchanged(
    experiment: ExperimentLogger, parent_run_id: str, tmp_path: Path
) -> None:
    document = {"name": "log₁₀", "mean": 0.5, "columns": ["a", "b"], "gamma": None}

    run_id = experiment(
        "child",
        params={},
        metrics={},
        artifacts={"data.json": document, "data.yaml": document},
    )

    as_json = download_artifacts(
        run_id=run_id, artifact_path="data.json", dst_path=str(tmp_path)
    )
    as_yaml = download_artifacts(
        run_id=run_id, artifact_path="data.yaml", dst_path=str(tmp_path)
    )
    assert json.loads(Path(as_json).read_text()) == document
    assert yaml.safe_load(Path(as_yaml).read_text()) == document


def test_reloaded_pipeline_gives_the_same_output(
    experiment: ExperimentLogger, parent_run_id: str, tmp_path: Path
) -> None:
    features = np.random.default_rng(0).uniform(1.0, 10.0, size=(20, 4))
    pipeline = make_pipeline(
        FunctionTransformer(np.log10), StandardScaler(), PCA(n_components=2)
    ).fit(features)

    run_id = experiment(
        "child", params={}, metrics={}, artifacts={"pca.skops": pipeline}
    )

    reloaded = skops.io.load(
        download_artifacts(
            run_id=run_id, artifact_path="pca.skops", dst_path=str(tmp_path)
        )
    )
    np.testing.assert_array_equal(
        reloaded.transform(features), pipeline.transform(features)
    )


def test_stores_matplotlib_and_plotly_figure_artifacts(
    experiment: ExperimentLogger, parent_run_id: str
) -> None:
    run_id = experiment(
        "child",
        params={},
        metrics={},
        artifacts={"curve.png": Figure(), "cloud.html": go.Figure()},
    )

    artifacts = mlflow.MlflowClient().list_artifacts(run_id)
    assert sorted(a.path for a in artifacts) == ["cloud.html", "curve.png"]


def test_uploads_existing_files_and_folders_under_the_given_name(
    experiment: ExperimentLogger, parent_run_id: str, tmp_path: Path
) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("a file")
    export = tmp_path / "export"
    export.mkdir()
    (export / "weights.bin").write_bytes(b"weights")

    run_id = experiment(
        "child", params={}, metrics={}, artifacts={"readme.txt": notes, "model": export}
    )

    fetched = str(tmp_path / "fetched")
    readme = download_artifacts(
        run_id=run_id, artifact_path="readme.txt", dst_path=fetched
    )
    weights = download_artifacts(
        run_id=run_id, artifact_path="model/weights.bin", dst_path=fetched
    )
    assert Path(readme).read_text() == "a file"
    assert Path(weights).read_bytes() == b"weights"


def test_names_with_subfolders_are_kept(
    experiment: ExperimentLogger, parent_run_id: str, tmp_path: Path
) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("a file")
    table = pd.DataFrame({"value": [1.0]})
    artifacts = {
        "tables/weights.csv": table,
        "a/b/table.parquet": table,
        "a/b/data.json": {},
        "docs/readme.txt": notes,
    }

    run_id = experiment("child", params={}, metrics={}, artifacts=artifacts)

    for name in artifacts:
        fetched = download_artifacts(
            run_id=run_id, artifact_path=name, dst_path=str(tmp_path / "fetched")
        )
        assert Path(fetched).is_file()


def test_requires_an_active_parent_run(experiment: ExperimentLogger) -> None:
    with pytest.raises(RuntimeError, match="run"):
        experiment("child", params={}, metrics={}, artifacts={})

    assert mlflow.search_runs(experiment_names=[experiment.name]).empty


def test_rejects_a_parent_run_of_another_experiment(
    experiment: ExperimentLogger, other_experiment: ExperimentLogger
) -> None:
    with other_experiment.start_run("sweep") as parent:
        with pytest.raises(RuntimeError, match=experiment.name):
            experiment("child", params={}, metrics={}, artifacts={})

        assert child_runs(parent.info.run_id) == []


@pytest.mark.parametrize("name", ["model.pkl", "table"])
def test_unknown_suffix_fails_before_a_run_exists(
    experiment: ExperimentLogger, parent_run_id: str, name: str
) -> None:
    with pytest.raises(ValueError, match=name):
        experiment(
            "child", params={}, metrics={}, artifacts={"data.json": {}, name: {}}
        )

    assert child_runs(parent_run_id) == []


def test_missing_path_fails_before_a_run_exists(
    experiment: ExperimentLogger, parent_run_id: str, tmp_path: Path
) -> None:
    with pytest.raises(FileNotFoundError, match="absent"):
        experiment(
            "child",
            params={},
            metrics={},
            artifacts={"data.json": {}, "model": tmp_path / "absent"},
        )

    assert child_runs(parent_run_id) == []


def fail_to_write(value: object, path: Path) -> None:
    """Fail like a full disk would."""
    raise OSError("disk full")


def test_failed_artifact_marks_the_child_run_failed(
    experiment: ExperimentLogger, parent_run_id: str
) -> None:
    experiment.register_writer(".full", fail_to_write)

    with pytest.raises(OSError, match="disk full"):
        experiment("child", params={}, metrics={}, artifacts={"table.full": 1})

    [child] = child_runs(parent_run_id)
    assert child.info.status == "FAILED"
    assert mlflow.active_run().info.run_id == parent_run_id


# --- register_writer ---


def test_registered_writer_logs_the_value_under_the_name(
    experiment: ExperimentLogger, parent_run_id: str, tmp_path: Path
) -> None:
    weights = torch.arange(6.0)
    experiment.register_writer(".pt", torch.save)

    run_id = experiment(
        "child", params={}, metrics={}, artifacts={"model/weights.pt": weights}
    )

    fetched = download_artifacts(
        run_id=run_id, artifact_path="model/weights.pt", dst_path=str(tmp_path)
    )
    assert torch.equal(torch.load(fetched, weights_only=True), weights)


@pytest.mark.parametrize("suffix", [".csv", ".json", ".pt"])
def test_registering_a_taken_suffix_raises(
    experiment: ExperimentLogger, suffix: str
) -> None:
    if suffix == ".pt":
        experiment.register_writer(suffix, torch.save)

    with pytest.raises(ValueError, match=suffix):
        experiment.register_writer(suffix, torch.save)


@pytest.mark.parametrize("suffix", ["pt", "", ".", ".tar.gz"])
def test_registering_something_that_is_no_suffix_raises(
    experiment: ExperimentLogger, suffix: str
) -> None:
    with pytest.raises(ValueError, match="suffix"):
        experiment.register_writer(suffix, torch.save)


def test_registrations_stay_with_their_object(
    experiment: ExperimentLogger,
    other_experiment: ExperimentLogger,
    parent_run_id: str,
) -> None:
    other_experiment.register_writer(".pt", torch.save)

    with pytest.raises(ValueError, match="weights.pt"):
        experiment("child", params={}, metrics={}, artifacts={"weights.pt": 1})


# --- load ---


@pytest.mark.parametrize("name", ["table.csv", "table.parquet"])
@pytest.mark.parametrize(
    "index",
    [pd.Index([7, 3], name="row"), pd.RangeIndex(2)],
    ids=["named index", "default index"],
)
def test_load_returns_logged_tables_unchanged(
    experiment: ExperimentLogger, parent_run_id: str, name: str, index: pd.Index
) -> None:
    table = pd.DataFrame({"value": [0.1, -2.5], "source": [0, 1]}, index=index)
    run_id = experiment("child", params={}, metrics={}, artifacts={name: table})

    loaded = experiment.load(run_id, name)

    assert_frame_equal(loaded[name], table, check_exact=True)


@pytest.mark.parametrize("name", ["data.json", "data.yaml"])
def test_load_returns_logged_dicts_unchanged(
    experiment: ExperimentLogger, parent_run_id: str, name: str
) -> None:
    document = {"name": "log₁₀", "mean": 0.5, "columns": ["a", "b"], "gamma": None}
    run_id = experiment("child", params={}, metrics={}, artifacts={name: document})

    assert experiment.load(run_id, name) == {name: document}


def test_loaded_pipeline_gives_the_same_output(
    experiment: ExperimentLogger, parent_run_id: str
) -> None:
    features = np.random.default_rng(0).uniform(1.0, 10.0, size=(20, 4))
    pipeline = make_pipeline(
        FunctionTransformer(np.log10), StandardScaler(), PCA(n_components=2)
    ).fit(features)
    run_id = experiment(
        "child", params={}, metrics={}, artifacts={"pca.skops": pipeline}
    )

    loaded = experiment.load(run_id, "pca.skops")["pca.skops"]

    np.testing.assert_array_equal(
        loaded.transform(features), pipeline.transform(features)
    )


def test_load_returns_exactly_the_requested_names(
    experiment: ExperimentLogger, parent_run_id: str
) -> None:
    table = pd.DataFrame({"value": [1.0]})
    run_id = experiment(
        "child",
        params={},
        metrics={},
        artifacts={"a.parquet": table, "b.json": {"b": 1}, "c.json": {"c": 2}},
    )

    loaded = experiment.load(run_id, "a.parquet", "c.json")

    assert list(loaded) == ["a.parquet", "c.json"]
    assert loaded["c.json"] == {"c": 2}


def test_load_finds_names_with_subfolders(
    experiment: ExperimentLogger, parent_run_id: str
) -> None:
    table = pd.DataFrame({"value": [1.0]})
    run_id = experiment(
        "child", params={}, metrics={}, artifacts={"tables/weights.csv": table}
    )

    loaded = experiment.load(run_id, "tables/weights.csv")

    assert_frame_equal(loaded["tables/weights.csv"], table)


def test_load_reads_files_that_were_not_logged_by_the_logger(
    experiment: ExperimentLogger, parent_run_id: str
) -> None:
    mlflow.log_dict({"fits": 3}, "settings.json")

    assert experiment.load(parent_run_id, "settings.json") == {
        "settings.json": {"fits": 3}
    }


def test_load_without_names_raises(
    experiment: ExperimentLogger, parent_run_id: str
) -> None:
    with pytest.raises(ValueError, match="at least one"):
        experiment.load(parent_run_id)


@pytest.mark.parametrize("name", ["cloud.html", "curve.png", "notes.txt", "weights"])
def test_load_rejects_a_name_without_a_reader(
    experiment: ExperimentLogger, parent_run_id: str, name: str
) -> None:
    mlflow.log_dict({}, "data.json")

    with pytest.raises(ValueError, match=name):
        experiment.load(parent_run_id, "data.json", name)


def test_load_raises_for_an_artifact_the_run_does_not_hold(
    experiment: ExperimentLogger, parent_run_id: str
) -> None:
    mlflow.log_dict({}, "data.json")

    with pytest.raises(FileNotFoundError, match="missing.json"):
        experiment.load(parent_run_id, "data.json", "missing.json")


def test_load_rejects_a_run_of_another_experiment(
    experiment: ExperimentLogger, other_experiment: ExperimentLogger
) -> None:
    with other_experiment.start_run("foreign") as run:
        mlflow.log_dict({}, "data.json")

    with pytest.raises(ValueError, match=run.info.run_id):
        experiment.load(run.info.run_id, "data.json")


def test_load_passes_options_to_the_reader(
    experiment: ExperimentLogger, parent_run_id: str
) -> None:
    table = pd.DataFrame({"count": ["3", "None"]})
    run_id = experiment("child", params={}, metrics={}, artifacts={"table.csv": table})

    by_default = experiment.load(run_id, "table.csv")["table.csv"]
    with_option = experiment.load(
        run_id, "table.csv", options={"table.csv": {"keep_default_na": False}}
    )["table.csv"]

    assert by_default["count"].isna().tolist() == [False, True]
    assert with_option["count"].tolist() == ["3", "None"]


def test_load_options_override_the_defaults_of_a_built_in_reader(
    experiment: ExperimentLogger, parent_run_id: str
) -> None:
    table = pd.DataFrame({"value": [1.0, 2.0], "source": [0, 1]})
    run_id = experiment(
        "child", params={}, metrics={}, artifacts={"table.parquet": table}
    )

    loaded = experiment.load(
        run_id, "table.parquet", options={"table.parquet": {"columns": ["value"]}}
    )

    assert list(loaded["table.parquet"].columns) == ["value"]


def test_load_options_apply_only_to_their_own_name(
    experiment: ExperimentLogger, parent_run_id: str
) -> None:
    table = pd.DataFrame({"count": ["3", "None"]})
    run_id = experiment(
        "child", params={}, metrics={}, artifacts={"a.csv": table, "b.csv": table}
    )

    loaded = experiment.load(
        run_id, "a.csv", "b.csv", options={"a.csv": {"keep_default_na": False}}
    )

    assert loaded["a.csv"]["count"].tolist() == ["3", "None"]
    assert loaded["b.csv"]["count"].isna().tolist() == [False, True]


def test_load_rejects_options_for_a_name_that_was_not_requested(
    experiment: ExperimentLogger, parent_run_id: str
) -> None:
    mlflow.log_dict({}, "data.json")

    with pytest.raises(ValueError, match="other.json"):
        experiment.load(parent_run_id, "data.json", options={"other.json": {}})


# --- register_reader ---


def test_registered_reader_loads_the_file_under_the_name(
    experiment: ExperimentLogger, parent_run_id: str
) -> None:
    weights = torch.arange(6.0)
    experiment.register_writer(".pt", torch.save)
    experiment.register_reader(".pt", lambda path: torch.load(path, weights_only=True))
    run_id = experiment(
        "child", params={}, metrics={}, artifacts={"model/weights.pt": weights}
    )

    loaded = experiment.load(run_id, "model/weights.pt")

    assert torch.equal(loaded["model/weights.pt"], weights)


@pytest.mark.parametrize(
    "suffix", [".csv", ".json", ".yaml", ".parquet", ".skops", ".pt"]
)
def test_registering_a_taken_reader_suffix_raises(
    experiment: ExperimentLogger, suffix: str
) -> None:
    if suffix == ".pt":
        experiment.register_reader(suffix, torch.load)

    with pytest.raises(ValueError, match=suffix):
        experiment.register_reader(suffix, torch.load)


@pytest.mark.parametrize("suffix", ["pt", "", ".", ".tar.gz"])
def test_registering_a_reader_for_something_that_is_no_suffix_raises(
    experiment: ExperimentLogger, suffix: str
) -> None:
    with pytest.raises(ValueError, match="suffix"):
        experiment.register_reader(suffix, torch.load)


def test_reader_registrations_stay_with_their_object(
    experiment: ExperimentLogger,
    other_experiment: ExperimentLogger,
    parent_run_id: str,
) -> None:
    experiment.register_writer(".pt", torch.save)
    other_experiment.register_reader(".pt", torch.load)
    run_id = experiment(
        "child", params={}, metrics={}, artifacts={"weights.pt": torch.arange(3.0)}
    )

    with pytest.raises(ValueError, match="weights.pt"):
        experiment.load(run_id, "weights.pt")


def test_registered_reader_receives_the_options_of_its_name(
    experiment: ExperimentLogger, parent_run_id: str
) -> None:
    experiment.register_writer(".pt", torch.save)
    experiment.register_reader(".pt", lambda path, **options: options)
    run_id = experiment(
        "child", params={}, metrics={}, artifacts={"weights.pt": torch.arange(3.0)}
    )

    loaded = experiment.load(
        run_id, "weights.pt", options={"weights.pt": {"weights_only": True}}
    )

    assert loaded == {"weights.pt": {"weights_only": True}}


# --- ExperimentLogger.log_figures ---


def test_logs_figures_to_the_open_run_and_returns_the_rest(
    experiment: ExperimentLogger,
) -> None:
    results = {
        "score": 0.5,
        "curve": Figure(),
        "cloud": go.Figure(),
        "label": "text",
    }

    with experiment.start_run("study") as run:
        rest = experiment.log_figures(results)

    artifacts = mlflow.MlflowClient().list_artifacts(run.info.run_id)
    assert rest == {"score": 0.5, "label": "text"}
    assert sorted(a.path for a in artifacts) == ["cloud.html", "curve.png"]


@pytest.mark.parametrize("results", [{"curve": Figure()}, {"score": 0.5}, {}])
def test_log_figures_without_an_open_run_raises_and_creates_none(
    experiment: ExperimentLogger, results: dict
) -> None:
    runs_before = len(mlflow.search_runs(search_all_experiments=True))

    with pytest.raises(RuntimeError, match="run"):
        experiment.log_figures(results)

    assert mlflow.active_run() is None
    assert len(mlflow.search_runs(search_all_experiments=True)) == runs_before


def test_log_figures_rejects_a_run_of_another_experiment(
    experiment: ExperimentLogger, other_experiment: ExperimentLogger
) -> None:
    with (
        other_experiment.start_run("study") as run,
        pytest.raises(RuntimeError, match=experiment.name),
    ):
        experiment.log_figures({"curve": Figure()})

    assert mlflow.MlflowClient().list_artifacts(run.info.run_id) == []


# --- ExperimentLogger.latest_finished_run ---


def test_finds_the_newest_finished_run_of_its_experiment(
    experiment: ExperimentLogger, other_experiment: ExperimentLogger
) -> None:
    make_run(experiment.name, start_time=1_000)
    newest = make_run(experiment.name, start_time=2_000)
    make_run(other_experiment.name, start_time=3_000)

    assert experiment.latest_finished_run(RUN_NAME)["run_id"] == newest


@pytest.mark.parametrize("status", ["FAILED", "KILLED", "RUNNING"])
def test_lookup_skips_newer_runs_that_did_not_finish(
    experiment: ExperimentLogger, status: str
) -> None:
    finished = make_run(experiment.name, start_time=1_000)
    make_run(experiment.name, start_time=2_000, status=status)

    assert experiment.latest_finished_run(RUN_NAME)["run_id"] == finished


def test_lookup_filters_by_name_and_extra_filter(
    experiment: ExperimentLogger,
) -> None:
    wanted = make_run(experiment.name, start_time=1_000, params={"kind": "a"})
    make_run(experiment.name, start_time=2_000, params={"kind": "b"})
    make_run(experiment.name, start_time=3_000, run_name="other")

    run = experiment.latest_finished_run(RUN_NAME, " and params.kind = 'a'")

    assert run["run_id"] == wanted


def test_lookup_raises_without_a_finished_run(experiment: ExperimentLogger) -> None:
    make_run(experiment.name, start_time=1_000, status="FAILED")

    with pytest.raises(ValueError, match=RUN_NAME):
        experiment.latest_finished_run(RUN_NAME)
