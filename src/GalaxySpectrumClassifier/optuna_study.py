"""Build Optuna studies from a YAML config, for any trainer class.

``optuna_support`` holds what every study shares and knows nothing about trainers
or datasets. This module adds what a study needs to train models: the datasets of
a config, one trial that trains and evaluates a model, and the assembly of all
of it into an ``OptunaExperiment``.
"""

import copy
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import mlflow
import optuna
import pandas as pd
import yaml

from GalaxySpectrumClassifier.base import TrainerProtocol
from GalaxySpectrumClassifier.data import TabularDataset
from GalaxySpectrumClassifier.mlflow_support import ExperimentLogger
from GalaxySpectrumClassifier.optuna_support import (
    OptunaExperiment,
    OptunaObjective,
    suggest_from_space,
)
from GalaxySpectrumClassifier.optuna_types import (
    DatasetSplit,
    EvaluateWithData,
    SamplerFactory,
    SuggestFromData,
    Visualization,
)
from GalaxySpectrumClassifier.simple_trainer import SimpleTrainer
from GalaxySpectrumClassifier.utils import to_numbers


def config_datasets(config: dict[str, Any]) -> DatasetSplit:
    """Load the train and test dataset of a config without its excluded columns.

    Args:
        config: Study config with the sections ``train_dataset`` and
            ``test_dataset`` and the list ``excluded_columns``. An empty list
            keeps every column.

    Returns:
        The training dataset, the test dataset and the parameters to log on the
        parent MLflow run.

    Raises:
        ValueError: If ``excluded_columns`` is missing, or names a column that a
            dataset does not have.
    """
    # No default: a forgotten entry would silently train on every column,
    # including ones, such as the metallicity, that must not be features.
    if "excluded_columns" not in config:
        raise ValueError(
            "The config has no excluded_columns entry; list the columns to leave "
            "out, or [] to keep them all."
        )
    excluded = config["excluded_columns"]
    train_dataset = TabularDataset.from_config(config["train_dataset"])
    test_dataset = TabularDataset.from_config(config["test_dataset"])

    for name, dataset in (("train", train_dataset), ("test", test_dataset)):
        # A misspelled name would otherwise silently keep the column as a feature.
        unknown = [c for c in excluded if c not in dataset.feature_columns]
        if unknown:
            raise ValueError(
                f"Excluded columns {unknown} are not features of the {name} dataset; "
                f"it has {dataset.feature_columns}."
            )
        dataset.set_format(
            columns=[c for c in dataset.feature_columns if c not in excluded]
        )
    return train_dataset, test_dataset, {"excluded_columns": ",".join(excluded)}


def fit_and_evaluate(
    params: dict[str, Any],
    config: dict[str, Any],
    train_dataset: TabularDataset,
    test_dataset: TabularDataset,
    *,
    trainer_class: type[TrainerProtocol],
) -> dict[str, Any]:
    """Train a model with the sampled parameters and evaluate it on the test data.

    The trained model is not saved: a trial is fully reproducible from the
    ``config.yaml`` logged to its MLflow run, and storing every model (about
    0.5 GB each for the random forests) costs far more disk space than retraining
    a chosen trial. It must be called inside an open MLflow run.

    Args:
        params: Sampled ``model_kwargs``; they win over the config's own.
        config: Study config; its ``trainer`` section builds the trainer.
        train_dataset: Dataset the model is fitted on.
        test_dataset: Dataset the model is evaluated on.
        trainer_class: Trainer class to use, e.g. ``SimpleTrainer``. Only the
            interface all trainers share is used: ``from_config``, ``train`` and
            ``evaluate``.

    Returns:
        All configured metrics, including figures.
    """
    # A copy per trial, so changes do not leak between trials or into the caller.
    trial_config = copy.deepcopy(config)
    trial_config["trainer"].setdefault("model_kwargs", {}).update(params)
    # The study configs intentionally have no calibrator, so this trains the
    # bare classifier for speed and simplicity.
    trainer = trainer_class.from_config(trial_config["trainer"])
    # Epoch-based trainers choose their best epoch on the validation data; the
    # others ignore it. The reported metrics are therefore those of the data the
    # epoch was chosen on, which the study configs accept for the MLP.
    trainer.train(train_dataset, validation_data=test_dataset)
    mlflow.log_text(yaml.safe_dump(trial_config), "config.yaml")
    return trainer.evaluate(test_dataset)


def suggest_from_config(
    trial: optuna.Trial, config: dict[str, Any], train_dataset: TabularDataset
) -> dict[str, Any]:
    """Sample every parameter of the search space declared in the config.

    Args:
        trial: The running Optuna trial.
        config: Study config; ``optimization.search_space`` declares the space.
        train_dataset: Not used here. Other sampling functions need it, for
            example to offer the columns of the dataset, and all share one
            signature.

    Returns:
        The sampled value of every parameter.
    """
    return suggest_from_space(trial, config["optimization"]["search_space"])


def numeric_params(front: pd.DataFrame) -> pd.DataFrame:
    """Pick the ``params.*`` columns of the Pareto trials and convert them to numbers.

    MLflow stores params as text; as numbers they sort right.

    Args:
        front: The Pareto rows of ``OptunaExperiment.trials``.

    Returns:
        The parameter columns, numeric where all values are numbers.
    """
    return front.filter(like="params.").apply(to_numbers)


def build_study(
    config_path: str | Path,
    *,
    sampler: SamplerFactory,
    visualization: Visualization,
    mlruns_dir: str | Path,
    trainer_class: type[TrainerProtocol] = SimpleTrainer,
    datasets: Callable[[dict[str, Any]], DatasetSplit] = config_datasets,
    suggest: SuggestFromData = suggest_from_config,
    evaluate: EvaluateWithData = fit_and_evaluate,
) -> OptunaExperiment:
    """Build the datasets and the objective of a study and set up the study.

    Args:
        config_path: YAML config of the study.
        sampler: Optuna sampler class.
        visualization: Called by ``OptunaExperiment.visualize`` with the trials
            and, as ``config``, the loaded config.
        mlruns_dir: Folder whose subfolder, named like the experiment, receives
            the MLflow artifacts of a new experiment.
        trainer_class: Trainer class that fits and evaluates the models.
        datasets: Dataset builder, called with the config. The default loads
            the config's train and test dataset without its excluded columns.
        suggest: Samples the parameters of a trial, called with the trial, the
            config and the training dataset. The default samples the config's
            search space.
        evaluate: Scores the sampled parameters, called as
            ``evaluate(params, config, train_dataset, test_dataset,
            trainer_class=trainer_class)`` like ``fit_and_evaluate``. The default trains the sampled model kwargs on the training data.

    Returns:
        The study, ready to run or to read back.
    """
    config = yaml.safe_load(Path(config_path).read_text())
    train_dataset, test_dataset, dataset_params = datasets(config)
    optimization = config["optimization"]
    objectives = optimization["objectives"]
    logger = ExperimentLogger(
        optimization["experiment_name"],
        Path(mlruns_dir, optimization["experiment_name"]).resolve().as_uri(),
        tracking_uri=optimization["tracking_uri"],
    )
    objective = OptunaObjective(
        logger=logger,
        # The hooks get their arguments by position, so their parameter names are
        # free; only trainer_class is a keyword, as in fit_and_evaluate.
        suggest=lambda trial: suggest(trial, config, train_dataset),
        evaluate=lambda params: evaluate(
            params, config, train_dataset, test_dataset, trainer_class=trainer_class
        ),
        objectives=objectives,
    )
    return OptunaExperiment(
        logger=logger,
        run_name=optimization["run_name"],
        study_name=optimization["study_name"],
        storage=optimization["storage"],
        load_if_exists=optimization["load_if_exists"],
        n_trials=optimization["n_trials"],
        # The first objective is the main metric.
        objective_metric=next(iter(objectives)),
        sampler_seed=optimization["sampler_seed"],
        sampler_kwargs=optimization.get("sampler_kwargs"),
        output_path=config["trainer"]["output_path"],
        config_path=config_path,
        sampler=sampler,
        objective=objective,
        pareto_params=numeric_params,
        log_params={
            **dataset_params,
            "train_rows": len(train_dataset),
            "test_rows": len(test_dataset),
        },
        visualization=partial(visualization, config=config),
    )
