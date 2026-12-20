from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import mlflow
import optuna
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from GalaxySpectrumClassifier.mlflow_support import ExperimentLogger
from GalaxySpectrumClassifier.optuna_support import OptunaExperiment, pareto_table

RUN_NAME = "study"
N_TRIALS = 6


# --- stand-ins for the experiment-specific callbacks ---


def record_trial(
    logger: ExperimentLogger,
    trial: optuna.Trial,
    params: dict[str, Any],
    metrics: dict[str, float],
) -> None:
    """Do what the notebook objectives do per trial, without training.

    That is: one nested MLflow run, and the metrics and run id kept as user
    attributes of the trial, which OptunaExperiment reads back.
    """
    with logger.start_run(f"trial_{trial.number}", nested=True) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
    trial.set_user_attr("metrics", metrics)
    trial.set_user_attr("run_id", run.info.run_id)


class SingleObjective:
    """Maximizes a score that is the sampled parameter itself."""

    def __init__(self, logger: ExperimentLogger) -> None:
        self.logger = logger

    @staticmethod
    def directions() -> list[str]:
        return ["maximize"]

    def __call__(self, trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", 0.0, 1.0)
        record_trial(self.logger, trial, {"x": x}, {"score": x})
        return x


class ParetoObjective:
    """Maximizes a score while minimizing a size, like the model-size study."""

    def __init__(self, logger: ExperimentLogger) -> None:
        self.logger = logger

    @staticmethod
    def directions() -> list[str]:
        return ["maximize", "minimize"]

    def __call__(self, trial: optuna.Trial) -> tuple[float, int]:
        x = trial.suggest_float("x", 0.0, 1.0)
        size = trial.suggest_int("size", 1, 5)
        record_trial(
            self.logger,
            trial,
            {"x": x, "size": size},
            {"score": x, "model_size": size},
        )
        return x, size


class FailingObjective(SingleObjective):
    """Like SingleObjective, but its third trial fails inside the trial's run."""

    def __call__(self, trial: optuna.Trial) -> float:
        if trial.number == 2:
            with self.logger.start_run(f"trial_{trial.number}", nested=True):
                raise RuntimeError("boom")
        return super().__call__(trial)


def all_params(front: pd.DataFrame) -> pd.DataFrame:
    """pareto_params callback that shows every logged param."""
    return front.filter(regex=r"^params\.")


def no_plot(trials: pd.DataFrame, **kwargs: Any) -> None:
    """visualization callback that draws nothing."""


# --- helpers ---


def study_settings(
    tmp_path: Path, experiment_name: str, tracking_uri: str
) -> dict[str, Any]:
    """The plain-value constructor arguments of a small study."""
    # Only attached to the parent run; the experiment never reads it.
    config_path = tmp_path / "config.yaml"
    config_path.write_text("attached: true\n")
    return {
        "logger": ExperimentLogger(
            experiment_name, "file:///unused", tracking_uri=tracking_uri
        ),
        "run_name": RUN_NAME,
        "study_name": f"study-{uuid4().hex}",
        # In-memory Optuna storage: the tests read results back from MLflow.
        "storage": None,
        "load_if_exists": False,
        "n_trials": N_TRIALS,
        "objective_metric": "score",
        "sampler_seed": 7,
        "output_path": tmp_path / "results",
        "config_path": config_path,
    }


def make_experiment(settings: dict[str, Any], **overrides: Any) -> OptunaExperiment:
    """Build an experiment from the stand-ins; keyword arguments replace them."""
    arguments = {
        "sampler": optuna.samplers.RandomSampler,
        "objective": SingleObjective(settings["logger"]),
        "pareto_params": all_params,
        "log_params": {},
        "visualization": no_plot,
        **settings,
        **overrides,
    }
    return OptunaExperiment(**arguments)


def parent_run(experiment_name: str) -> pd.Series:
    """The study's parent run, looked up independently of the library."""
    runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        filter_string=f"tags.mlflow.runName = '{RUN_NAME}'",
    )
    assert len(runs) == 1
    return runs.iloc[0]


def child_runs(experiment_name: str) -> pd.DataFrame:
    """The trial runs nested under the study's parent run."""
    parent_id = parent_run(experiment_name)["run_id"]
    return mlflow.search_runs(
        experiment_names=[experiment_name],
        filter_string=f"tags.mlflow.parentRunId = '{parent_id}'",
    )


def tagged_front(children: pd.DataFrame) -> set[str]:
    """Run ids of the child runs tagged as Pareto front."""
    if "tags.pareto_front" not in children.columns:
        return set()
    return set(children.loc[children["tags.pareto_front"] == "true", "run_id"])


def non_dominated(children: pd.DataFrame) -> set[str]:
    """Run ids of the Pareto front of ParetoObjective, computed by brute force."""
    points = list(
        zip(
            children["run_id"],
            children["metrics.score"],
            children["metrics.model_size"],
        )
    )

    def dominates(a: tuple, b: tuple) -> bool:
        # Higher score and lower size are better.
        no_worse = a[1] >= b[1] and a[2] <= b[2]
        better = a[1] > b[1] or a[2] < b[2]
        return no_worse and better

    return {p[0] for p in points if not any(dominates(q, p) for q in points)}


@pytest.fixture
def settings(tmp_path: Path, mlflow_experiment: str, tracking_uri: str) -> dict:
    return study_settings(tmp_path, mlflow_experiment, tracking_uri)


@pytest.fixture
def finished_study(settings: dict) -> dict:
    """Run a single-objective study once and return its settings."""
    make_experiment(settings).run()
    return settings


# --- run ---


def test_run_logs_one_child_run_per_trial(
    finished_study: dict, mlflow_experiment: str
) -> None:
    children = child_runs(mlflow_experiment)

    assert len(children) == N_TRIALS
    assert (children["status"] == "FINISHED").all()


def test_run_logs_config_and_settings_on_parent_run(
    settings: dict, mlflow_experiment: str
) -> None:
    make_experiment(settings, log_params={"extra": 1}).run()

    parent = parent_run(mlflow_experiment)
    artifacts = mlflow.MlflowClient().list_artifacts(parent["run_id"])
    assert "config.yaml" in {artifact.path for artifact in artifacts}
    assert parent["params.n_trials"] == str(N_TRIALS)
    assert parent["params.objective_metric"] == "score"
    # Handed in from outside.
    assert parent["params.extra"] == "1"


def test_run_builds_sampler_with_seed_and_sampler_kwargs(settings: dict) -> None:
    received = []

    def recording_sampler(**kwargs: Any) -> optuna.samplers.BaseSampler:
        received.append(kwargs)
        return optuna.samplers.RandomSampler(seed=kwargs["seed"])

    make_experiment(
        settings, sampler=recording_sampler, sampler_kwargs={"option": 3}
    ).run()

    assert received == [{"seed": 7, "option": 3}]


def test_run_writes_result_tables(finished_study: dict, mlflow_experiment: str) -> None:
    parent_id = parent_run(mlflow_experiment)["run_id"]
    results_path = finished_study["output_path"] / parent_id

    results = pd.read_csv(results_path / "results.csv")
    front = pd.read_csv(results_path / "pareto_front.csv")

    assert len(results) == N_TRIALS
    assert {"trial", "x", "run_id", "score"} <= set(results.columns)
    assert set(results["run_id"]) == set(child_runs(mlflow_experiment)["run_id"])
    # A single-objective front is the best trial.
    assert len(front) == 1


def test_run_logs_best_trial_of_single_objective_study(
    finished_study: dict, mlflow_experiment: str
) -> None:
    children = child_runs(mlflow_experiment)
    best = children.loc[children["metrics.score"].idxmax()]

    parent = parent_run(mlflow_experiment)

    assert parent["params.best_child_run_id"] == best["run_id"]
    assert parent["params.best_x"] == best["params.x"]
    assert parent["metrics.best_score"] == pytest.approx(best["metrics.score"])


def test_run_tags_best_trial_as_front_of_single_objective_study(
    finished_study: dict, mlflow_experiment: str
) -> None:
    children = child_runs(mlflow_experiment)
    best = children.loc[children["metrics.score"].idxmax(), "run_id"]

    assert tagged_front(children) == {best}


def test_run_tags_pareto_front_of_multi_objective_study(
    settings: dict, mlflow_experiment: str
) -> None:
    make_experiment(settings, objective=ParetoObjective(settings["logger"])).run()

    children = child_runs(mlflow_experiment)

    assert tagged_front(children) == non_dominated(children)


def test_run_does_not_log_best_trial_of_multi_objective_study(
    settings: dict, mlflow_experiment: str
) -> None:
    make_experiment(settings, objective=ParetoObjective(settings["logger"])).run()

    assert "params.best_child_run_id" not in parent_run(mlflow_experiment).index


def test_run_returns_pareto_table(settings: dict, mlflow_experiment: str) -> None:
    table = make_experiment(
        settings, objective=ParetoObjective(settings["logger"])
    ).run()

    assert set(table["run_id"]) == tagged_front(child_runs(mlflow_experiment))


# --- running a study again ---


@pytest.fixture
def stored_settings(settings: dict, tmp_path: Path) -> dict:
    """Settings whose Optuna study lives in a database, like after a restart."""
    return {**settings, "storage": f"sqlite:///{tmp_path / 'optuna.db'}"}


def test_run_continues_a_stored_study_when_asked_to(
    stored_settings: dict, mlflow_experiment: str
) -> None:
    settings = {**stored_settings, "load_if_exists": True}

    make_experiment(settings).run()
    second = make_experiment(settings)
    second.run()

    study = optuna.load_study(
        study_name=settings["study_name"], storage=settings["storage"]
    )
    assert [trial.number for trial in study.trials] == list(range(2 * N_TRIALS))
    # The new MLflow run holds only the trials of its own run.
    assert len(second.trials()) == N_TRIALS


def test_run_refuses_a_stored_study_when_not_asked_to_continue(
    stored_settings: dict, mlflow_experiment: str
) -> None:
    make_experiment(stored_settings).run()

    with pytest.raises(optuna.exceptions.DuplicatedStudyError):
        make_experiment(stored_settings).run()

    study = optuna.load_study(
        study_name=stored_settings["study_name"], storage=stored_settings["storage"]
    )
    assert len(study.trials) == N_TRIALS
    # The refused run left nothing in MLflow; parent_run expects exactly one.
    parent_run(mlflow_experiment)


def test_a_rerun_writes_its_results_to_a_new_folder(settings: dict) -> None:
    make_experiment(settings).run()
    [first] = list(settings["output_path"].iterdir())
    first_results = (first / "results.csv").read_text()

    make_experiment(settings).run()

    folders = list(settings["output_path"].iterdir())
    assert len(folders) == 2
    assert first in folders
    assert (first / "results.csv").read_text() == first_results


def test_reading_results_uses_the_newest_finished_run(
    settings: dict, mlflow_experiment: str
) -> None:
    make_experiment(settings).run()
    first_trials = set(child_runs(mlflow_experiment)["run_id"])

    # Another seed, so the second run has other trials.
    make_experiment(settings, sampler_seed=8).run()
    experiment = make_experiment(settings)
    trials = experiment.trials()

    assert len(trials) == N_TRIALS
    assert not set(trials["run_id"]) & first_trials
    best = trials.loc[trials["metrics.score"].idxmax()]
    assert experiment.best_trial() == {"x": best["params.x"]}


# --- a failing trial ---


def test_a_failing_trial_fails_its_run_and_the_study_run(
    settings: dict, mlflow_experiment: str
) -> None:
    experiment = make_experiment(
        settings, objective=FailingObjective(settings["logger"])
    )

    with pytest.raises(RuntimeError, match="boom"):
        experiment.run()

    assert parent_run(mlflow_experiment)["status"] == "FAILED"
    statuses = child_runs(mlflow_experiment)["status"]
    assert statuses.value_counts().to_dict() == {"FINISHED": 2, "FAILED": 1}
    # Nothing finished, so there is nothing to read back.
    with pytest.raises(ValueError, match=RUN_NAME):
        experiment.trials()


def test_reading_results_skips_a_newer_failed_run(
    settings: dict, mlflow_experiment: str
) -> None:
    make_experiment(settings).run()
    first_trials = set(child_runs(mlflow_experiment)["run_id"])
    failing = make_experiment(settings, objective=FailingObjective(settings["logger"]))
    with pytest.raises(RuntimeError, match="boom"):
        failing.run()

    trials = make_experiment(settings).trials()

    assert set(trials["run_id"]) == first_trials


# --- reading results back from MLflow ---
# Each test uses a new OptunaExperiment, like a notebook after a kernel restart.


def test_trials_marks_pareto_front(
    finished_study: dict, mlflow_experiment: str
) -> None:
    trials = make_experiment(finished_study).trials()

    assert len(trials) == N_TRIALS
    assert set(trials.loc[trials["on_front"], "run_id"]) == tagged_front(
        child_runs(mlflow_experiment)
    )


def test_trials_raises_without_finished_run(settings: dict) -> None:
    with pytest.raises(ValueError, match=RUN_NAME):
        make_experiment(settings).trials()


def test_trials_raises_for_run_without_trials(settings: dict) -> None:
    experiment = make_experiment(settings)
    with experiment.logger.start_run(RUN_NAME):
        pass

    with pytest.raises(ValueError, match="has no trials"):
        experiment.trials()


def test_trials_without_pareto_tags_has_no_front(settings: dict) -> None:
    experiment = make_experiment(settings)
    # A study of another kind stored under the same name: children, but no tags.
    with (
        experiment.logger.start_run(RUN_NAME),
        experiment.logger.start_run("child", nested=True),
    ):
        pass

    assert not experiment.trials()["on_front"].any()


def test_best_trial_returns_params_of_best_child(
    finished_study: dict, mlflow_experiment: str
) -> None:
    children = child_runs(mlflow_experiment)
    best = children.loc[children["metrics.score"].idxmax()]

    assert make_experiment(finished_study).best_trial() == {"x": best["params.x"]}


def test_best_trial_raises_for_multi_objective_study(settings: dict) -> None:
    with pytest.raises(ValueError, match="multi-objective"):
        make_experiment(
            settings, objective=ParetoObjective(settings["logger"])
        ).best_trial()


def test_show_pareto_shows_params_chosen_by_callback(
    settings: dict, mlflow_experiment: str
) -> None:
    make_experiment(settings, objective=ParetoObjective(settings["logger"])).run()
    received = []

    def size_only(front: pd.DataFrame) -> pd.DataFrame:
        received.append(front)
        return front[["params.size"]]

    table = make_experiment(
        settings, objective=ParetoObjective(settings["logger"]), pareto_params=size_only
    ).show_pareto()

    assert "params.size" in table.columns
    assert "params.x" not in table.columns
    # The callback only sees the trials on the front.
    assert received[0]["on_front"].all()


@pytest.mark.parametrize(
    ("plot_kwargs", "kwargs", "expected"),
    [
        # The run name is the default title.
        (None, {}, {"title": RUN_NAME}),
        # Call arguments override plot_kwargs, which override the default.
        (
            {"title": "custom", "a": 1},
            {"a": 2, "b": 3},
            {"title": "custom", "a": 2, "b": 3},
        ),
    ],
)
def test_visualize_passes_trials_and_options(
    finished_study: dict,
    plot_kwargs: dict | None,
    kwargs: dict,
    expected: dict,
) -> None:
    calls = []

    def recording_plot(trials: pd.DataFrame, **options: Any) -> None:
        calls.append((trials, options))

    experiment = make_experiment(
        finished_study, visualization=recording_plot, plot_kwargs=plot_kwargs
    )
    experiment.visualize(**kwargs)

    [(trials, options)] = calls
    assert len(trials) == N_TRIALS
    assert "on_front" in trials.columns
    assert options == expected


# --- pareto_table ---


@st.composite
def trial_tables(draw: Callable) -> pd.DataFrame:
    """Tables shaped like OptunaExperiment.trials, with at least one front trial."""
    n = draw(st.integers(1, 10))

    def column(values: st.SearchStrategy) -> list:
        """Draw one value per row."""
        return draw(st.lists(values, min_size=n, max_size=n))

    return pd.DataFrame(
        {
            "run_id": [f"run{i}" for i in range(n)],
            "params.p": column(st.integers(-1000, 1000)),
            "metrics.m": column(st.floats(0.0, 1.0)),
            "tags.other": "x",
            "on_front": draw(
                st.lists(st.booleans(), min_size=n, max_size=n).filter(any)
            ),
        }
    )


@given(trials=trial_tables())
def test_pareto_table_keeps_exactly_the_front_rows(trials: pd.DataFrame) -> None:
    table = pareto_table(trials, all_params)

    assert sorted(table["run_id"]) == sorted(trials.loc[trials["on_front"], "run_id"])


@given(trials=trial_tables(), ascending=st.booleans())
def test_pareto_table_sorts_by_requested_column(
    trials: pd.DataFrame, ascending: bool
) -> None:
    column = pareto_table(trials, all_params, sort_by="params.p", ascending=ascending)[
        "params.p"
    ]

    if ascending:
        assert column.is_monotonic_increasing
    else:
        assert column.is_monotonic_decreasing


def test_pareto_table_keeps_column_names_and_drops_other_columns() -> None:
    trials = pd.DataFrame(
        {
            "run_id": ["r"],
            "params.p": ["1"],
            "metrics.m": [0.5],
            "tags.other": ["x"],
            "on_front": [True],
        }
    )

    assert list(pareto_table(trials, all_params).columns) == [
        "run_id",
        "params.p",
        "metrics.m",
    ]


def test_pareto_table_raises_without_front_trials() -> None:
    trials = pd.DataFrame({"run_id": ["r"], "metrics.m": [0.5], "on_front": [False]})

    with pytest.raises(ValueError, match="Pareto front"):
        pareto_table(trials, all_params)


def test_pareto_table_raises_for_unknown_sort_column() -> None:
    trials = pd.DataFrame({"run_id": ["r"], "metrics.m": [0.5], "on_front": [True]})

    with pytest.raises(KeyError, match="missing"):
        pareto_table(trials, all_params, sort_by="missing")
