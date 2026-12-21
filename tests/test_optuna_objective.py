from collections.abc import Iterator, Mapping
from typing import Any
from uuid import uuid4

import mlflow
import optuna
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from matplotlib.figure import Figure

from GalaxySpectrumClassifier.mlflow_support import ExperimentLogger
from GalaxySpectrumClassifier.optuna_support import (
    OptunaExperiment,
    OptunaObjective,
    suggest_from_space,
)

# --- suggest_from_space ---


def ask() -> optuna.Trial:
    """A fresh trial of an in-memory study."""
    return optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0)).ask()


@st.composite
def int_specs(draw: st.DrawFn) -> dict[str, Any]:
    """Integer entries, with and without a step."""
    low = draw(st.integers(-100, 100))
    step = draw(st.integers(1, 10))
    # high on the step grid, else Optuna warns and lowers it.
    high = low + step * draw(st.integers(0, 20))
    spec = {"type": "int", "low": low, "high": high}
    if draw(st.booleans()):
        spec["step"] = step
    return spec


@st.composite
def float_specs(draw: st.DrawFn) -> dict[str, Any]:
    """Float entries, linear or logarithmic."""
    low = draw(st.floats(1e-3, 10.0))
    high = low + draw(st.floats(0.0, 10.0))
    spec = {"type": "float", "low": low, "high": high}
    if draw(st.booleans()):
        spec["log"] = True
    return spec


categorical_specs = st.lists(
    st.sampled_from(["a", "b", "c", True, False, None]), min_size=1, unique=True
).map(lambda choices: {"type": "categorical", "choices": choices})


@settings(deadline=None)
@given(spec=int_specs())
def test_suggested_int_is_within_bounds_and_on_step(spec: dict[str, Any]) -> None:
    value = suggest_from_space(ask(), {"p": spec})["p"]

    assert spec["low"] <= value <= spec["high"]
    assert (value - spec["low"]) % spec.get("step", 1) == 0


@settings(deadline=None)
@given(spec=float_specs())
def test_suggested_float_is_within_bounds(spec: dict[str, Any]) -> None:
    value = suggest_from_space(ask(), {"p": spec})["p"]

    assert spec["low"] <= value <= spec["high"]


@settings(deadline=None)
@given(spec=categorical_specs)
def test_suggested_category_is_one_of_the_choices(spec: dict[str, Any]) -> None:
    assert suggest_from_space(ask(), {"p": spec})["p"] in spec["choices"]


def test_suggestions_are_recorded_on_the_trial() -> None:
    trial = ask()

    params = suggest_from_space(
        trial,
        {
            "a": {"type": "int", "low": 1, "high": 3},
            "b": {"type": "categorical", "choices": ["x", "y"]},
        },
    )

    assert params == trial.params
    assert list(params) == ["a", "b"]


def test_suggest_from_space_raises_for_unknown_type() -> None:
    with pytest.raises(ValueError, match="bogus"):
        suggest_from_space(ask(), {"p": {"type": "bogus"}})


# --- OptunaObjective ---


def fixed_params(trial: optuna.Trial) -> dict[str, Any]:
    """suggest callback with known values."""
    return {
        "n": trial.suggest_int("n", 3, 3),
        "mode": trial.suggest_categorical("mode", ["fast"]),
    }


def fixed_metrics(params: dict[str, Any]) -> Mapping[str, Any]:
    """evaluate callback with known values."""
    return {"score": 0.5, "loss": 0.25}


def make_objective(logger: ExperimentLogger, **overrides: Any) -> OptunaObjective:
    arguments = {
        "logger": logger,
        "suggest": fixed_params,
        "evaluate": fixed_metrics,
        "objectives": {"score": "maximize"},
        **overrides,
    }
    return OptunaObjective(**arguments)


@pytest.fixture
def logger(mlflow_experiment: str, tracking_uri: str) -> ExperimentLogger:
    """A logger on the fresh experiment of this test."""
    return ExperimentLogger(
        mlflow_experiment, "file:///unused", tracking_uri=tracking_uri
    )


@pytest.fixture
def parent_run(logger: ExperimentLogger) -> Iterator[mlflow.ActiveRun]:
    """The study's parent run, which OptunaExperiment opens before optimizing."""
    with logger.start_run("study") as run:
        yield run


def evaluate_trial(objective: OptunaObjective) -> tuple[optuna.Trial, Any]:
    """Call the objective on a fresh trial; return the trial and the result."""
    study = optuna.create_study(directions=objective.directions())
    trial = study.ask()
    return trial, objective(trial)


def child_runs(parent: mlflow.ActiveRun) -> list:
    return mlflow.MlflowClient().search_runs(
        experiment_ids=[parent.info.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{parent.info.run_id}'",
    )


def artifact_paths(run_id: str) -> set[str]:
    return {a.path for a in mlflow.MlflowClient().list_artifacts(run_id)}


def test_directions_follow_the_order_of_the_objectives(
    logger: ExperimentLogger,
) -> None:
    objective = make_objective(
        logger, objectives={"loss": "minimize", "score": "maximize"}
    )

    assert objective.directions() == ["minimize", "maximize"]


def test_single_objective_returns_a_number(
    logger: ExperimentLogger, parent_run: mlflow.ActiveRun
) -> None:
    _, result = evaluate_trial(make_objective(logger))

    assert result == 0.5


def test_several_objectives_return_values_in_order(
    logger: ExperimentLogger,
    parent_run: mlflow.ActiveRun,
) -> None:
    objective = make_objective(
        logger, objectives={"loss": "minimize", "score": "maximize"}
    )

    _, result = evaluate_trial(objective)

    assert result == (0.25, 0.5)


def test_an_objective_can_be_a_sampled_parameter(
    logger: ExperimentLogger,
    parent_run: mlflow.ActiveRun,
) -> None:
    objective = make_objective(
        logger, objectives={"score": "maximize", "n": "minimize"}
    )

    _, result = evaluate_trial(objective)

    assert result == (0.5, 3)


def test_evaluate_receives_the_suggested_params(
    logger: ExperimentLogger,
    parent_run: mlflow.ActiveRun,
) -> None:
    received = []

    def recording_evaluate(params: dict[str, Any]) -> Mapping[str, Any]:
        received.append(params)
        return fixed_metrics(params)

    evaluate_trial(make_objective(logger, evaluate=recording_evaluate))

    assert received == [{"n": 3, "mode": "fast"}]


def test_trial_is_logged_as_a_nested_run(
    logger: ExperimentLogger, parent_run: mlflow.ActiveRun
) -> None:
    trial, _ = evaluate_trial(make_objective(logger))

    [run] = child_runs(parent_run)
    assert run.info.run_name == f"trial_{trial.number}"
    assert run.info.status == "FINISHED"
    assert run.data.params == {"n": "3", "mode": "fast"}
    assert run.data.metrics == {"score": 0.5, "loss": 0.25}


def test_trial_keeps_metrics_and_run_id(
    logger: ExperimentLogger, parent_run: mlflow.ActiveRun
) -> None:
    trial, _ = evaluate_trial(make_objective(logger))

    [run] = child_runs(parent_run)
    assert trial.user_attrs["metrics"] == {"score": 0.5, "loss": 0.25}
    assert trial.user_attrs["run_id"] == run.info.run_id


def test_figures_become_artifacts_and_unloggable_values_are_dropped(
    logger: ExperimentLogger,
    parent_run: mlflow.ActiveRun,
) -> None:
    def mixed_results(params: dict[str, Any]) -> Mapping[str, Any]:
        return {
            "score": 0.5,
            "curve": Figure(),
            "undefined": float("nan"),
            "label": "text",
        }

    trial, _ = evaluate_trial(make_objective(logger, evaluate=mixed_results))

    [run] = child_runs(parent_run)
    assert run.data.metrics == {"score": 0.5}
    assert trial.user_attrs["metrics"] == {"score": 0.5}
    assert "curve.png" in artifact_paths(run.info.run_id)


def test_evaluate_can_log_to_the_trial_run(
    logger: ExperimentLogger, parent_run: mlflow.ActiveRun
) -> None:
    def logging_evaluate(params: dict[str, Any]) -> Mapping[str, Any]:
        mlflow.log_text("a: 1\n", "config.yaml")
        return fixed_metrics(params)

    evaluate_trial(make_objective(logger, evaluate=logging_evaluate))

    [run] = child_runs(parent_run)
    assert "config.yaml" in artifact_paths(run.info.run_id)


def test_pruning_while_suggesting_leaves_no_run(
    logger: ExperimentLogger,
    parent_run: mlflow.ActiveRun,
) -> None:
    def prune(trial: optuna.Trial) -> dict[str, Any]:
        raise optuna.TrialPruned()

    with pytest.raises(optuna.TrialPruned):
        evaluate_trial(make_objective(logger, suggest=prune))

    assert child_runs(parent_run) == []


def test_a_failing_evaluate_marks_the_trial_run_failed(
    logger: ExperimentLogger, parent_run: mlflow.ActiveRun
) -> None:
    def failing_evaluate(params: dict[str, Any]) -> Mapping[str, Any]:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        evaluate_trial(make_objective(logger, evaluate=failing_evaluate))

    [run] = child_runs(parent_run)
    assert run.info.status == "FAILED"
    # The study's run stays open for whatever the caller does next.
    assert mlflow.active_run().info.run_id == parent_run.info.run_id


def test_raises_for_unknown_objective_name(
    logger: ExperimentLogger, parent_run: mlflow.ActiveRun
) -> None:
    objective = make_objective(logger, objectives={"typo": "maximize"})

    with pytest.raises(ValueError, match="typo"):
        evaluate_trial(objective)


def test_raises_for_objective_that_is_both_param_and_metric(
    logger: ExperimentLogger,
    parent_run: mlflow.ActiveRun,
) -> None:
    objective = make_objective(
        logger, evaluate=lambda params: {"n": 1.0}, objectives={"n": "minimize"}
    )

    with pytest.raises(ValueError, match="both"):
        evaluate_trial(objective)


# --- together with OptunaExperiment ---


def test_experiment_runs_an_optuna_objective(
    tmp_path: Any, logger: ExperimentLogger
) -> None:
    space = {"x": {"type": "float", "low": 0.0, "high": 1.0}}
    objective = OptunaObjective(
        logger=logger,
        suggest=lambda trial: suggest_from_space(trial, space),
        evaluate=lambda params: {"score": params["x"]},
        objectives={"score": "maximize"},
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text("attached: true\n")
    experiment = OptunaExperiment(
        logger=logger,
        run_name="study",
        study_name=f"study-{uuid4().hex}",
        storage=None,
        load_if_exists=False,
        n_trials=4,
        objective_metric="score",
        sampler_seed=1,
        output_path=tmp_path / "results",
        config_path=config_path,
        sampler=optuna.samplers.RandomSampler,
        objective=objective,
        pareto_params=lambda front: front.filter(like="params."),
        log_params={},
        visualization=lambda trials, **kwargs: None,
    )

    front = experiment.run()

    trials = experiment.trials()
    best = trials.loc[trials["metrics.score"].idxmax()]
    assert front["run_id"].tolist() == [best["run_id"]]
    assert experiment.best_trial() == {"x": best["params.x"]}
