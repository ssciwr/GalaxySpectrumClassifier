"""Run Optuna studies, log them to MLflow and read the results back.

Only what every study shares lives here. Whatever differs between experiments
(sampler, objective, logged settings, parameter columns and plots) is passed in,
so a new experiment needs no change to this module.
"""

from pathlib import Path
from typing import Any

import mlflow
import optuna
import pandas as pd

from GalaxySpectrumClassifier.mlflow_support import ExperimentLogger, clean_metrics
from GalaxySpectrumClassifier.optuna_types import (
    Evaluate,
    ParetoParams,
    SamplerFactory,
    StudyObjective,
    Suggest,
    Visualization,
)


def pareto_table(
    trials: pd.DataFrame,
    pareto_params: ParetoParams,
    sort_by: str | list[str] | None = None,
    ascending: bool | list[bool] = True,
) -> pd.DataFrame:
    """Return parameters and metrics of the trials on the Pareto front.

    Args:
        trials: Table as returned by ``OptunaExperiment.trials``.
        pareto_params: Called with the front rows of ``trials``; returns the
            ``params.*`` columns to show, converted to whatever types they
            should sort as.
        sort_by: Column name or list of names, e.g. ``"metrics.f1_macro"``.
            None keeps the order of ``trials``.
        ascending: Sort direction, a bool or one bool per ``sort_by`` column.

    Returns:
        pd.DataFrame: ``run_id``, parameter and metric columns, one row per
        Pareto trial.

    Raises:
        ValueError: If there are no Pareto trials.
        KeyError: If ``sort_by`` names an unknown column.
    """
    front = trials[trials["on_front"]]
    if front.empty:
        raise ValueError("There are no Pareto front trials.")

    table = pd.concat(
        [
            front[["run_id"]],
            pareto_params(front),
            front.filter(like="metrics."),
        ],
        axis=1,
    )

    if sort_by is None:
        return table
    else:
        return table.sort_values(sort_by, ascending=ascending)


def suggest_from_space(
    trial: optuna.Trial, search_space: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Sample every parameter of a declarative search space.

    Args:
        trial: The running Optuna trial.
        search_space: Parameter name mapped to its entry. ``type`` is ``"int"``
            or ``"float"`` with ``low``, ``high`` and optional ``step`` (and
            ``log`` for floats), or ``"categorical"`` with ``choices``.

    Returns:
        dict[str, Any]: The sampled value of every parameter, in the order of
        ``search_space``.

    Raises:
        ValueError: If an entry has an unknown ``type``.
    """
    return {
        name: _suggest_param(trial, name, spec) for name, spec in search_space.items()
    }


def _suggest_param(
    trial: optuna.Trial, name: str, spec: dict[str, Any]
) -> bool | int | float | str | None:
    """Map one search-space entry to the matching Optuna suggestion."""
    param_type = spec["type"]
    if param_type == "int":
        return trial.suggest_int(
            name, spec["low"], spec["high"], step=spec.get("step", 1)
        )
    elif param_type == "float":
        return trial.suggest_float(
            name,
            spec["low"],
            spec["high"],
            step=spec.get("step"),
            log=spec.get("log", False),
        )
    elif param_type == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    else:
        raise ValueError(f"Unsupported Optuna parameter type: {param_type}")


class OptunaObjective:
    """Objective that runs every trial in its own nested MLflow run.

    What is sampled and how it is scored are passed in; this class does the
    bookkeeping that ``OptunaExperiment`` relies on to read a study back.
    """

    def __init__(
        self,
        *,
        logger: ExperimentLogger,
        suggest: Suggest,
        evaluate: Evaluate,
        objectives: dict[str, str],
    ) -> None:
        """Bind the callbacks and the values to optimize.

        Args:
            logger: Logs the trial runs into the experiment of the study.
            suggest: Samples the parameters of a trial. A trial it prunes leaves
                no MLflow run.
            evaluate: Scores the parameters. It is called inside the trial's
                MLflow run, so it can log further artifacts there. Figures it
                returns are stored as artifacts.
            objectives: Name of each value to optimize mapped to ``"maximize"``
                or ``"minimize"``. A name refers to a metric returned by
                ``evaluate`` or to a parameter returned by ``suggest``. The
                order is the order of the study's values.
        """
        self.logger = logger
        self.suggest = suggest
        self.evaluate = evaluate
        self.objectives = dict(objectives)

    def directions(self) -> list[str]:
        """Return the study directions, in the order of the objective values."""
        return list(self.objectives.values())

    def __call__(self, trial: optuna.Trial) -> float | tuple[float, ...]:
        """Run one trial.

        Args:
            trial: The running Optuna trial.

        Returns:
            float | tuple[float, ...]: The value of the single objective, or one
            value per objective.

        Raises:
            ValueError: If an objective name is neither a metric nor a
                parameter, or is both.
        """
        # Sampled before the run is opened, so pruning here leaves no run.
        params = self.suggest(trial)
        metrics = self._evaluate_in_run(trial, params)
        values = self._objective_values(params, metrics)
        if len(values) == 1:
            return values[0]
        else:
            return values

    def _evaluate_in_run(
        self, trial: optuna.Trial, params: dict[str, Any]
    ) -> dict[str, float]:
        """Evaluate the parameters in a nested run and record the results."""
        # nested=True attaches the run to the study's parent run.
        with self.logger.start_run(f"trial_{trial.number}", nested=True) as run:
            mlflow.log_params(params)
            metrics = clean_metrics(self.logger.log_figures(self.evaluate(params)))
            mlflow.log_metrics(metrics)
        # OptunaExperiment needs both for its result tables and Pareto tags.
        trial.set_user_attr("metrics", metrics)
        trial.set_user_attr("run_id", run.info.run_id)
        return metrics

    def _objective_values(
        self, params: dict[str, Any], metrics: dict[str, float]
    ) -> tuple[float, ...]:
        """Look up the value of every objective among metrics and parameters."""
        # Picking one silently would optimize something the user did not mean.
        ambiguous = [n for n in self.objectives if n in params and n in metrics]
        if ambiguous:
            raise ValueError(
                f"Objectives that are both a param and a metric: {ambiguous}"
            )
        values = {**params, **metrics}
        unknown = [n for n in self.objectives if n not in values]
        if unknown:
            raise ValueError(f"Unknown objectives {unknown}; available: {list(values)}")
        return tuple(values[name] for name in self.objectives)


class OptunaExperiment:
    """One Optuna study: runs it, logs it to MLflow and reads the results back.

    Only ``run`` trains. All other methods read the latest
    finished run from MLflow, so they work after a kernel restart.
    """

    def __init__(
        self,
        *,
        logger: ExperimentLogger,
        run_name: str,
        study_name: str,
        storage: str | None,
        load_if_exists: bool,
        n_trials: int,
        objective_metric: str,
        sampler_seed: int,
        output_path: str | Path,
        config_path: str | Path,
        sampler: SamplerFactory,
        objective: StudyObjective,
        pareto_params: ParetoParams,
        log_params: dict[str, Any],
        visualization: Visualization,
        sampler_kwargs: dict[str, Any] | None = None,
        plot_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Bind the settings and building blocks of the study.

        Args:
            logger: The MLflow experiment of the study.
            run_name: Name of the study's parent run.
            study_name: Optuna study name.
            storage: Optuna storage URL, None keeps the study in memory.
            load_if_exists: Whether to continue a stored study of the same name.
            n_trials: Number of trials of a run.
            objective_metric: Name of the metric the objective returns first.
            sampler_seed: Seed of the sampler.
            output_path: Folder the result tables are written below.
            config_path: File attached to the parent run; it is not read here.
            sampler: Optuna sampler class, e.g. ``optuna.samplers.TPESampler``.
            objective: The objective to optimize, already bound to its data.
            pareto_params: Picks the parameter columns of ``show_pareto``, see
                ``pareto_table``.
            log_params: Settings, beyond the common ones, to log on the parent
                run, e.g. which columns were excluded from the datasets.
            visualization: Called by ``visualize`` as
                ``visualization(trials, **kwargs)``.
            sampler_kwargs: Further keyword arguments of ``sampler``. None keeps
                Optuna's defaults.
            plot_kwargs: Default keyword arguments of ``visualization``.
        """
        self.logger = logger
        self.run_name = run_name
        self.study_name = study_name
        self.storage = storage
        self.load_if_exists = load_if_exists
        self.n_trials = n_trials
        self.objective_metric = objective_metric
        self.sampler_seed = sampler_seed
        self.output_path = Path(output_path)
        self.config_path = Path(config_path)
        self.sampler = sampler
        self.objective = objective
        self.pareto_params = pareto_params
        self.log_params = dict(log_params)
        self.visualization = visualization
        self.sampler_kwargs = dict(sampler_kwargs) if sampler_kwargs is not None else {}
        self.plot_kwargs = dict(plot_kwargs) if plot_kwargs is not None else {}

    def run(self) -> pd.DataFrame:
        """Optimize the study and log everything to MLflow.

        Result tables are written to ``<output_path>/<parent run id>/``.

        Returns:
            pd.DataFrame: The Pareto front, which is the best trial of a
            single-objective study.
        """
        study = self._create_study()

        # Parent run for the study; each trial is a nested child run.
        with self.logger.start_run(self.run_name) as parent:
            self._log_settings()
            study.optimize(self.objective, n_trials=self.n_trials)
            self._tag_pareto_front(study)
            # Optuna only defines a single best trial for one objective.
            if not self._is_multi_objective():
                self._log_best_trial(study)
            self._save_results(study, parent.info.run_id)
        return self.show_pareto()

    def trials(self) -> pd.DataFrame:
        """Return all trials of the latest finished run.

        Returns:
            pd.DataFrame: One MLflow child run per row, with a boolean
            ``on_front`` column marking the Pareto front.

        Raises:
            ValueError: If MLflow holds no finished run of the study, or the run
                has no trials.
        """
        parent_id = self.logger.latest_finished_run(self.run_name)["run_id"]
        trials = mlflow.search_runs(
            experiment_names=[self.logger.name],
            filter_string=f"tags.mlflow.parentRunId = '{parent_id}'",
        )
        if trials.empty:
            raise ValueError(f"Run {parent_id} has no trials.")
        # The column only exists if at least one run carries the tag.
        if "tags.pareto_front" in trials.columns:
            trials["on_front"] = trials["tags.pareto_front"].eq("true")
        else:
            trials["on_front"] = False
        return trials

    def best_trial(self) -> dict[str, str]:
        """Return the parameters of the best trial of a single-objective study.

        Returns:
            dict[str, str]: Parameters as stored in MLflow.

        Raises:
            ValueError: If the study is multi-objective, or MLflow holds no
                finished run of it.
        """
        if self._is_multi_objective():
            raise ValueError(
                "A multi-objective study has no single best trial; use show_pareto()."
            )
        # Requiring best_child_run_id skips runs of other kinds that were stored
        # under the same run name.
        parent = self.logger.latest_finished_run(
            self.run_name,
            " and params.best_child_run_id LIKE '%'",
        )
        return mlflow.get_run(parent["params.best_child_run_id"]).data.params

    def show_pareto(
        self,
        sort_by: str | list[str] | None = None,
        ascending: bool | list[bool] = True,
    ) -> pd.DataFrame:
        """Return the Pareto front of the latest finished run.

        Args:
            sort_by: Column name or list of names, e.g. ``"params.n_estimators"``.
                None keeps the MLflow order.
            ascending: Sort direction, a bool or one bool per ``sort_by`` column.

        Returns:
            pd.DataFrame: One row per Pareto trial, see ``pareto_table``.

        Raises:
            ValueError: If there is no finished run, or it has no trials or no
                Pareto trials.
            KeyError: If ``sort_by`` names an unknown column.
        """
        return pareto_table(self.trials(), self.pareto_params, sort_by, ascending)

    def visualize(self, **kwargs: Any) -> None:
        """Plot the trials of the latest finished run.

        Args:
            **kwargs: Passed to the visualization callback, overriding
                ``plot_kwargs``. ``title`` defaults to the run name.

        Raises:
            ValueError: If there is no finished run of the study.
        """
        # Later entries win: call arguments over plot_kwargs over the default.
        options = {
            "title": self.run_name,
            **self.plot_kwargs,
            **kwargs,
        }
        self.visualization(self.trials(), **options)

    def _create_study(self) -> optuna.Study:
        """Create the Optuna study."""
        # A persisted study survives a kernel restart. load_if_exists=False makes
        # a rerun raise instead of appending trials to the old study.
        return optuna.create_study(
            study_name=self.study_name,
            storage=self.storage,
            load_if_exists=self.load_if_exists,
            sampler=self.sampler(
                seed=self.sampler_seed,
                **self.sampler_kwargs,
            ),
            directions=self.objective.directions(),
        )

    def _is_multi_objective(self) -> bool:
        """Whether the objective returns more than one value."""
        return len(self.objective.directions()) > 1

    def _log_settings(self) -> None:
        """Log the config and study-level settings to the parent run."""
        mlflow.log_artifact(self.config_path)
        mlflow.log_params(
            {
                "config_path": str(self.config_path),
                "n_trials": self.n_trials,
                "objective_metric": self.objective_metric,
                **self.sampler_kwargs,
                **self.log_params,
            }
        )

    def _tag_pareto_front(self, study: optuna.Study) -> None:
        """Tag the Pareto child runs so they can be found in MLflow later."""
        client = mlflow.MlflowClient()
        for trial in study.best_trials:
            client.set_tag(trial.user_attrs["run_id"], "pareto_front", "true")

    def _log_best_trial(self, study: optuna.Study) -> None:
        """Mirror the best result onto the parent run."""
        best = study.best_trial
        mlflow.log_params({f"best_{k}": v for k, v in best.params.items()})
        mlflow.log_metric(f"best_{self.objective_metric}", best.value)
        mlflow.log_param("best_child_run_id", best.user_attrs["run_id"])

    def _save_results(self, study: optuna.Study, run_id: str) -> None:
        """Write all completed trials and the Pareto front as CSV files."""
        # One folder per run, so a rerun never overwrites earlier results.
        results_path = self.output_path / run_id
        results_path.mkdir(parents=True)
        tables = {
            "results.csv": study.get_trials(states=[optuna.trial.TrialState.COMPLETE]),
            "pareto_front.csv": study.best_trials,
        }
        for filename, trials in tables.items():
            table = pd.DataFrame([self._trial_row(trial) for trial in trials])
            table.to_csv(results_path / filename, index=False)
            mlflow.log_artifact(results_path / filename)

    def _trial_row(self, trial: optuna.trial.FrozenTrial) -> dict[str, Any]:
        """Flatten one Optuna trial into a results-table row."""
        attributes = dict(trial.user_attrs)
        # One column per metric instead of a single column holding a dict.
        metrics = attributes.pop("metrics")
        return {"trial": trial.number, **trial.params, **attributes, **metrics}
