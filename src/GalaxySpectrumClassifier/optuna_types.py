"""Protocols and type aliases that are only used in type hints."""

from collections.abc import Callable, Mapping
from typing import Any, Protocol

import optuna
import pandas as pd

from GalaxySpectrumClassifier.data import TabularDataset

# (train_dataset, test_dataset, params to log on the parent MLflow run)
type DatasetSplit = tuple[TabularDataset, TabularDataset, dict[str, Any]]

# Builds the sampler; called with ``seed`` and the config's ``sampler_kwargs``.
type SamplerFactory = Callable[..., optuna.samplers.BaseSampler]

# Picks the ``params.*`` columns of the Pareto trials that a results table shows.
type ParetoParams = Callable[[pd.DataFrame], pd.DataFrame]

# Samples the parameters of one trial; may raise ``optuna.TrialPruned``.
type Suggest = Callable[[optuna.Trial], dict[str, Any]]

# Scores the sampled parameters; returns metrics and possibly figures.
type Evaluate = Callable[[dict[str, Any]], Mapping[str, Any]]

# Like ``Suggest``, but called with the study config and the training dataset too:
# ``suggest(trial, config, train_dataset)``.
type SuggestFromData = Callable[
    [optuna.Trial, dict[str, Any], TabularDataset], dict[str, Any]
]

# Like ``Evaluate``, but with what the trial trains on:
# ``evaluate(params, config, train_dataset, test_dataset, trainer_class=...)``.
type EvaluateWithData = Callable[..., Mapping[str, Any]]

# Called as ``visualization(trials, **kwargs)``.
type Visualization = Callable[..., None]


class StudyObjective(Protocol):
    """A function Optuna can optimize, with what a study needs to read it back."""

    def __call__(self, trial: optuna.Trial) -> float | tuple[float, ...]:
        """Run one trial and return one value per study direction.

        Every completed trial must set two user attributes: ``metrics``, a dict
        of the trial's scalar metrics, and ``run_id``, the id of the nested
        MLflow run the trial was logged to.
        """
        ...

    def directions(self) -> list[str]:
        """Return the study directions, in the order of the objective values."""
        ...
