from collections.abc import Callable, Iterator, Sized
from pathlib import Path
from typing import Any
from uuid import uuid4

import mlflow
import numpy as np
import optuna
import pandas as pd
import pytest
import yaml
from GalaxySpectrumClassifier import SimpleTrainer
from hypothesis import given
from hypothesis import strategies as st

from GalaxySpectrumClassifier.optuna_study import (
    build_study,
    config_datasets,
    fit_and_evaluate,
    numeric_params,
    suggest_from_config,
)

RUN_NAME = "study"


# --- stand-ins and helpers ---


def make_trainer_class(
    calls: list[tuple[str, Any]], evaluation: dict[str, float]
) -> type:
    """Build a trainer class that records its calls and returns a fixed evaluation."""

    class RecordingTrainer:
        @classmethod
        def from_config(cls, config: dict[str, Any]) -> "RecordingTrainer":
            calls.append(("from_config", config))
            return cls()

        def train(self, train_data: Any, validation_data: Any = None) -> None:
            calls.append(("train", train_data))
            calls.append(("validation_data", validation_data))

        def evaluate(self, data: Any) -> dict[str, float]:
            calls.append(("evaluate", data))
            return dict(evaluation)

    return RecordingTrainer


def arguments_of(calls: list[tuple[str, Any]], name: str) -> list[Any]:
    """The arguments of all recorded calls with the given name."""
    return [argument for call, argument in calls if call == name]


def small_datasets(config: dict[str, Any]) -> tuple[Sized, Sized, dict[str, Any]]:
    """A dataset builder with three training rows and two test rows."""
    return [0, 1, 2], [0, 1], {"excluded_columns": "x"}


def write_csv_datasets(tmp_path: Path, excluded_columns: list[str]) -> dict[str, Any]:
    """Write a tiny train and test CSV and return a config that reads them.

    The source is readable from ``flux_a`` alone, so any forest fits it perfectly.
    """
    rng = np.random.default_rng(0)

    def frame(rows: int) -> pd.DataFrame:
        source = rng.integers(0, 2, rows)
        return pd.DataFrame(
            {
                "flux_a": source + rng.normal(0, 0.1, rows),
                "flux_b": rng.normal(0, 1, rows),
                "metallicity": rng.normal(0, 1, rows),
                "source": source,
            }
        )

    def dataset_section(name: str, rows: int) -> dict[str, Any]:
        path = tmp_path / f"{name}.csv"
        frame(rows).to_csv(path, index=False)
        return {
            "data_format": "csv",
            "label_columns": "source",
            "hf_dataset_kwargs": {
                "data_files": str(path),
                "cache_dir": str(tmp_path / "cache"),
            },
        }

    return {
        "excluded_columns": excluded_columns,
        "train_dataset": dataset_section("train", 60),
        "test_dataset": dataset_section("test", 30),
        "trainer": {
            "output_path": str(tmp_path / "trainer_output"),
            "model_type": "sklearn.ensemble.RandomForestClassifier",
            "model_args": None,
            "model_kwargs": {"random_state": 0},
            "task": "binary-classification",
            "metrics": [
                {
                    "name": "accuracy",
                    "type": "sklearn.metrics.accuracy_score",
                    "kwargs": None,
                    "needs_proba": False,
                }
            ],
            "seed": 0,
        },
    }


def write_study_config(
    tmp_path: Path,
    tracking_uri: str,
    experiment_name: str,
    *,
    objectives: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Write the YAML config of a two-trial study and return its path and content."""
    config = {
        "excluded_columns": [],
        "optimization": {
            "experiment_name": experiment_name,
            "run_name": RUN_NAME,
            "tracking_uri": tracking_uri,
            "n_trials": 2,
            "objectives": objectives or {"accuracy": "maximize"},
            "study_name": f"study-{uuid4().hex}",
            "sampler_seed": 7,
            # In-memory Optuna storage: the tests read results back from MLflow.
            "storage": None,
            "load_if_exists": False,
            "search_space": {"n_estimators": {"type": "int", "low": 1, "high": 5}},
        },
        "trainer": {"output_path": str(tmp_path / "results"), "model_kwargs": {}},
        **(extra or {}),
    }
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, config


def recording_visualization(
    calls: list[tuple[pd.DataFrame, dict[str, Any]]],
) -> Callable[..., None]:
    """A visualization callback that records its arguments instead of drawing."""

    def visualize(trials: pd.DataFrame, **kwargs: Any) -> None:
        calls.append((trials, kwargs))

    return visualize


def parent_run(experiment_name: str) -> pd.Series:
    """The study's parent run, looked up independently of the library."""
    runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        filter_string=f"tags.mlflow.runName = '{RUN_NAME}'",
    )
    assert len(runs) == 1
    return runs.iloc[0]


@pytest.fixture
def experiment_name() -> str:
    """A new experiment name per test, so that studies never see each other."""
    return f"test-{uuid4().hex}"


@pytest.fixture
def open_run(mlflow_experiment: str) -> Iterator[mlflow.ActiveRun]:
    """An open MLflow run, which ``fit_and_evaluate`` logs into."""
    mlflow.set_experiment(mlflow_experiment)
    with mlflow.start_run() as run:
        yield run


# --- fit_and_evaluate ---


def test_fit_and_evaluate_trains_on_the_train_data_and_evaluates_on_the_test_data(
    open_run: mlflow.ActiveRun,
) -> None:
    calls: list[tuple[str, Any]] = []
    trainer_class = make_trainer_class(calls, {"accuracy": 0.75})
    train_data, test_data = object(), object()

    result = fit_and_evaluate(
        {"n_estimators": 3},
        {"trainer": {}},
        train_data,
        test_data,
        trainer_class=trainer_class,
    )

    assert result == {"accuracy": 0.75}
    assert arguments_of(calls, "train") == [train_data]
    assert arguments_of(calls, "evaluate") == [test_data]


def test_fit_and_evaluate_hands_the_test_data_to_the_trainer_as_validation_data(
    open_run: mlflow.ActiveRun,
) -> None:
    # Epoch-based trainers pick their best epoch on the validation data, so
    # they need it during training; trainers that do not need it ignore it.
    calls: list[tuple[str, Any]] = []
    test_data = object()

    fit_and_evaluate(
        {},
        {"trainer": {}},
        object(),
        test_data,
        trainer_class=make_trainer_class(calls, {}),
    )

    assert arguments_of(calls, "validation_data") == [test_data]


def test_fit_and_evaluate_lets_the_sampled_params_win_over_the_model_kwargs(
    open_run: mlflow.ActiveRun,
) -> None:
    calls: list[tuple[str, Any]] = []
    config = {"trainer": {"model_kwargs": {"a": 1, "b": 2}}}

    fit_and_evaluate(
        {"b": 5, "c": 7},
        config,
        object(),
        object(),
        trainer_class=make_trainer_class(calls, {}),
    )

    (trainer_config,) = arguments_of(calls, "from_config")
    assert trainer_config["model_kwargs"] == {"a": 1, "b": 5, "c": 7}


def test_fit_and_evaluate_works_for_a_config_without_model_kwargs(
    open_run: mlflow.ActiveRun,
) -> None:
    calls: list[tuple[str, Any]] = []

    fit_and_evaluate(
        {"n_estimators": 3},
        {"trainer": {}},
        object(),
        object(),
        trainer_class=make_trainer_class(calls, {}),
    )

    (trainer_config,) = arguments_of(calls, "from_config")
    assert trainer_config["model_kwargs"] == {"n_estimators": 3}


def test_fit_and_evaluate_does_not_change_the_config_it_is_given(
    open_run: mlflow.ActiveRun,
) -> None:
    config = {"trainer": {"model_kwargs": {"a": 1}}}

    fit_and_evaluate(
        {"a": 2},
        config,
        object(),
        object(),
        trainer_class=make_trainer_class([], {}),
    )

    assert config == {"trainer": {"model_kwargs": {"a": 1}}}


def test_fit_and_evaluate_logs_the_config_of_the_trial_to_the_open_run(
    open_run: mlflow.ActiveRun,
) -> None:
    config = {"trainer": {"model_kwargs": {"a": 1}}}

    fit_and_evaluate(
        {"a": 2},
        config,
        object(),
        object(),
        trainer_class=make_trainer_class([], {}),
    )

    logged = mlflow.artifacts.load_text(f"{open_run.info.artifact_uri}/config.yaml")
    assert yaml.safe_load(logged) == {"trainer": {"model_kwargs": {"a": 2}}}


def test_fit_and_evaluate_trains_a_real_trainer_and_returns_its_metrics(
    tmp_path: Path, open_run: mlflow.ActiveRun
) -> None:
    config = write_csv_datasets(tmp_path, excluded_columns=["metallicity"])
    train_dataset, test_dataset, _ = config_datasets(config)

    result = fit_and_evaluate(
        {"n_estimators": 5},
        config,
        train_dataset,
        test_dataset,
        trainer_class=SimpleTrainer,
    )

    assert set(result) == {"accuracy"}
    assert result["accuracy"] == pytest.approx(1.0)


# --- suggest_from_config ---


def test_suggest_from_config_samples_the_search_space_of_the_config() -> None:
    config = {
        "optimization": {
            "search_space": {
                "n_estimators": {"type": "int", "low": 1, "high": 5},
                "criterion": {"type": "categorical", "choices": ["gini", "entropy"]},
            }
        }
    }
    trial = optuna.trial.FixedTrial({"n_estimators": 3, "criterion": "entropy"})

    params = suggest_from_config(trial, config, object())

    assert params == {"n_estimators": 3, "criterion": "entropy"}


@given(value=st.integers(min_value=1, max_value=5))
def test_suggest_from_config_returns_the_value_the_trial_chose(value: int) -> None:
    config = {
        "optimization": {
            "search_space": {"n_estimators": {"type": "int", "low": 1, "high": 5}}
        }
    }

    params = suggest_from_config(
        optuna.trial.FixedTrial({"n_estimators": value}), config, object()
    )

    assert params == {"n_estimators": value}


# --- numeric_params ---


def test_numeric_params_keeps_only_the_params_columns_as_numbers() -> None:
    front = pd.DataFrame(
        {
            "run_id": ["a", "b"],
            "params.n_estimators": ["100", "20"],
            "metrics.accuracy": [0.5, 0.6],
        }
    )

    shown = numeric_params(front)

    pd.testing.assert_frame_equal(
        shown, pd.DataFrame({"params.n_estimators": [100, 20]})
    )


def test_numeric_params_leaves_text_params_as_text() -> None:
    front = pd.DataFrame(
        {"params.class_weight": ["balanced", "None"], "params.depth": ["3", "4"]}
    )

    shown = numeric_params(front)

    assert shown["params.class_weight"].tolist() == ["balanced", "None"]
    assert shown["params.depth"].tolist() == [3, 4]


# --- config_datasets ---


def test_config_datasets_removes_the_excluded_columns_from_both_datasets(
    tmp_path: Path,
) -> None:
    config = write_csv_datasets(tmp_path, excluded_columns=["metallicity"])

    train_dataset, test_dataset, _ = config_datasets(config)

    assert train_dataset.feature_columns == ["flux_a", "flux_b"]
    assert test_dataset.feature_columns == ["flux_a", "flux_b"]


def test_config_datasets_reports_the_excluded_columns_to_log(tmp_path: Path) -> None:
    config = write_csv_datasets(tmp_path, excluded_columns=["metallicity", "flux_b"])

    _, _, params = config_datasets(config)

    assert params["excluded_columns"] == "metallicity,flux_b"


def test_config_datasets_keeps_every_column_for_an_empty_exclusion_list(
    tmp_path: Path,
) -> None:
    config = write_csv_datasets(tmp_path, excluded_columns=[])

    train_dataset, test_dataset, _ = config_datasets(config)

    expected = ["flux_a", "flux_b", "metallicity"]
    assert train_dataset.feature_columns == expected
    assert test_dataset.feature_columns == expected


def test_config_datasets_requires_the_excluded_columns_entry(tmp_path: Path) -> None:
    config = write_csv_datasets(tmp_path, excluded_columns=[])
    del config["excluded_columns"]

    with pytest.raises(ValueError, match="excluded_columns"):
        config_datasets(config)


def test_config_datasets_rejects_an_excluded_column_that_does_not_exist(
    tmp_path: Path,
) -> None:
    # A misspelled name would otherwise silently keep the column as a feature.
    config = write_csv_datasets(tmp_path, excluded_columns=["metallicty"])

    with pytest.raises(ValueError, match="metallicty"):
        config_datasets(config)


# --- build_study ---


def test_build_study_takes_the_settings_of_the_study_from_the_config(
    tmp_path: Path, tracking_uri: str, experiment_name: str
) -> None:
    config_path, config = write_study_config(tmp_path, tracking_uri, experiment_name)
    optimization = config["optimization"]

    experiment = build_study(
        config_path,
        sampler=optuna.samplers.RandomSampler,
        visualization=recording_visualization([]),
        mlruns_dir=tmp_path / "mlruns",
        trainer_class=make_trainer_class([], {}),
        datasets=small_datasets,
    )

    assert experiment.run_name == RUN_NAME
    assert experiment.study_name == optimization["study_name"]
    assert experiment.n_trials == 2
    assert experiment.sampler_seed == 7
    assert experiment.storage is None
    assert experiment.load_if_exists is False
    assert experiment.output_path == tmp_path / "results"
    assert experiment.config_path == config_path


def test_build_study_follows_the_objectives_of_the_config(
    tmp_path: Path, tracking_uri: str, experiment_name: str
) -> None:
    config_path, _ = write_study_config(
        tmp_path,
        tracking_uri,
        experiment_name,
        objectives={"accuracy": "maximize", "n_estimators": "minimize"},
    )

    experiment = build_study(
        config_path,
        sampler=optuna.samplers.RandomSampler,
        visualization=recording_visualization([]),
        mlruns_dir=tmp_path / "mlruns",
        trainer_class=make_trainer_class([], {}),
        datasets=small_datasets,
    )

    assert experiment.objective.directions() == ["maximize", "minimize"]
    # The first objective is the main metric.
    assert experiment.objective_metric == "accuracy"


def test_build_study_creates_the_mlflow_experiment_below_the_mlruns_folder(
    tmp_path: Path, tracking_uri: str, experiment_name: str
) -> None:
    config_path, _ = write_study_config(tmp_path, tracking_uri, experiment_name)
    mlruns_dir = tmp_path / "mlruns"

    build_study(
        config_path,
        sampler=optuna.samplers.RandomSampler,
        visualization=recording_visualization([]),
        mlruns_dir=mlruns_dir,
        trainer_class=make_trainer_class([], {}),
        datasets=small_datasets,
    )

    experiment = mlflow.get_experiment_by_name(experiment_name)
    assert experiment is not None
    expected = (mlruns_dir / experiment_name).resolve().as_uri()
    assert experiment.artifact_location == expected


def test_build_study_logs_the_dataset_params_and_row_counts_on_the_parent_run(
    tmp_path: Path, tracking_uri: str, experiment_name: str
) -> None:
    config_path, _ = write_study_config(tmp_path, tracking_uri, experiment_name)
    experiment = build_study(
        config_path,
        sampler=optuna.samplers.RandomSampler,
        visualization=recording_visualization([]),
        mlruns_dir=tmp_path / "mlruns",
        trainer_class=make_trainer_class([], {"accuracy": 0.5}),
        datasets=small_datasets,
    )

    experiment.run()

    run = parent_run(experiment_name)
    assert run["params.excluded_columns"] == "x"
    assert run["params.train_rows"] == "3"
    assert run["params.test_rows"] == "2"


def test_build_study_uses_the_config_datasets_by_default(
    tmp_path: Path, tracking_uri: str, experiment_name: str
) -> None:
    calls: list[tuple[str, Any]] = []
    csv_config = write_csv_datasets(tmp_path, excluded_columns=["metallicity"])
    config_path, _ = write_study_config(
        tmp_path,
        tracking_uri,
        experiment_name,
        extra={
            "excluded_columns": csv_config["excluded_columns"],
            "train_dataset": csv_config["train_dataset"],
            "test_dataset": csv_config["test_dataset"],
        },
    )
    experiment = build_study(
        config_path,
        sampler=optuna.samplers.RandomSampler,
        visualization=recording_visualization([]),
        mlruns_dir=tmp_path / "mlruns",
        trainer_class=make_trainer_class(calls, {"accuracy": 0.5}),
    )

    experiment.run()

    trained_on = arguments_of(calls, "train")
    assert len(trained_on) == 2
    assert all(data.feature_columns == ["flux_a", "flux_b"] for data in trained_on)


def test_build_study_runs_the_trials_with_the_given_trainer_class(
    tmp_path: Path, tracking_uri: str, experiment_name: str
) -> None:
    calls: list[tuple[str, Any]] = []
    config_path, _ = write_study_config(tmp_path, tracking_uri, experiment_name)
    experiment = build_study(
        config_path,
        sampler=optuna.samplers.RandomSampler,
        visualization=recording_visualization([]),
        mlruns_dir=tmp_path / "mlruns",
        trainer_class=make_trainer_class(calls, {"accuracy": 0.5}),
        datasets=small_datasets,
    )

    experiment.run()

    assert len(arguments_of(calls, "train")) == 2
    assert len(arguments_of(calls, "evaluate")) == 2


def test_build_study_reads_the_results_back_as_numbers(
    tmp_path: Path, tracking_uri: str, experiment_name: str
) -> None:
    config_path, _ = write_study_config(tmp_path, tracking_uri, experiment_name)
    experiment = build_study(
        config_path,
        sampler=optuna.samplers.RandomSampler,
        visualization=recording_visualization([]),
        mlruns_dir=tmp_path / "mlruns",
        trainer_class=make_trainer_class([], {"accuracy": 0.5}),
        datasets=small_datasets,
    )

    front = experiment.run()

    # MLflow stores params as text; the table shows them as numbers.
    assert pd.api.types.is_numeric_dtype(front["params.n_estimators"])
    assert "n_estimators" in experiment.best_trial()


def test_build_study_hands_the_config_to_the_visualization(
    tmp_path: Path, tracking_uri: str, experiment_name: str
) -> None:
    plot_calls: list[tuple[pd.DataFrame, dict[str, Any]]] = []
    config_path, config = write_study_config(tmp_path, tracking_uri, experiment_name)
    experiment = build_study(
        config_path,
        sampler=optuna.samplers.RandomSampler,
        visualization=recording_visualization(plot_calls),
        mlruns_dir=tmp_path / "mlruns",
        trainer_class=make_trainer_class([], {"accuracy": 0.5}),
        datasets=small_datasets,
    )
    experiment.run()

    experiment.visualize()

    ((trials, kwargs),) = plot_calls
    assert len(trials) == 2
    assert kwargs["config"] == config


def test_build_study_samples_with_the_given_suggest_function(
    tmp_path: Path, tracking_uri: str, experiment_name: str
) -> None:
    calls: list[tuple[str, Any]] = []
    suggest_arguments: list[tuple[Any, ...]] = []
    train_dataset, test_dataset = [0, 1, 2], [0, 1]
    config_path, config = write_study_config(tmp_path, tracking_uri, experiment_name)

    def suggest(
        trial: optuna.Trial, study_config: dict[str, Any], train_data: Any
    ) -> dict[str, Any]:
        suggest_arguments.append((trial, study_config, train_data))
        return {"n_estimators": 4}

    experiment = build_study(
        config_path,
        sampler=optuna.samplers.RandomSampler,
        visualization=recording_visualization([]),
        mlruns_dir=tmp_path / "mlruns",
        trainer_class=make_trainer_class(calls, {"accuracy": 0.5}),
        datasets=lambda study_config: (train_dataset, test_dataset, {}),
        suggest=suggest,
    )

    experiment.run()

    assert len(suggest_arguments) == 2
    for trial, study_config, train_data in suggest_arguments:
        assert isinstance(trial, optuna.Trial)
        assert study_config == config
        assert train_data is train_dataset
    # The sampled values reach the trainer, so the default evaluation still applies.
    for trainer_config in arguments_of(calls, "from_config"):
        assert trainer_config["model_kwargs"] == {"n_estimators": 4}


def test_build_study_scores_with_the_given_evaluate_function(
    tmp_path: Path, tracking_uri: str, experiment_name: str
) -> None:
    evaluate_arguments: list[tuple[dict[str, Any], dict[str, Any], Any, Any, Any]] = []
    train_dataset, test_dataset = [0, 1, 2], [0, 1]
    trainer_class = make_trainer_class([], {"accuracy": 0.1})
    config_path, config = write_study_config(tmp_path, tracking_uri, experiment_name)

    def evaluate(
        params: dict[str, Any],
        study_config: dict[str, Any],
        train_data: Any,
        test_data: Any,
        *,
        trainer_class: Any,
    ) -> dict[str, float]:
        evaluate_arguments.append(
            (params, study_config, train_data, test_data, trainer_class)
        )
        return {"accuracy": 0.9}

    experiment = build_study(
        config_path,
        sampler=optuna.samplers.RandomSampler,
        visualization=recording_visualization([]),
        mlruns_dir=tmp_path / "mlruns",
        trainer_class=trainer_class,
        datasets=lambda study_config: (train_dataset, test_dataset, {}),
        evaluate=evaluate,
    )

    experiment.run()

    assert len(evaluate_arguments) == 2
    for params, study_config, train_data, test_data, used_trainer in evaluate_arguments:
        assert set(params) == {"n_estimators"}
        assert study_config == config
        assert train_data is train_dataset
        assert test_data is test_dataset
        assert used_trainer is trainer_class
    # The metrics of the given function, not of the trainer, are what is stored.
    assert experiment.trials()["metrics.accuracy"].tolist() == [0.9, 0.9]
