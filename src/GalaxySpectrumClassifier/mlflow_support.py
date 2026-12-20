"""MLflow logging that is not tied to a particular experiment."""

import json
import math
import shutil
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import mlflow
import pandas as pd
import skops.io
import yaml
from matplotlib.figure import Figure
from mlflow.artifacts import download_artifacts
from mlflow.exceptions import MlflowException
from plotly.basedatatypes import BaseFigure


class ExperimentLogger:
    """Log runs, artifacts and figures into one MLflow experiment.

    The object works on MLflow's global tracking URI, which the constructor
    sets. Objects for different databases therefore cannot be used side by side.
    """

    def __init__(self, name: str, artifact_location: str, *, tracking_uri: str) -> None:
        """Select the database and get or create the experiment.

        Args:
            name: Name of the experiment.
            artifact_location: Artifact URI of a new experiment. An existing
                experiment keeps its own location.
            tracking_uri: MLflow database, set as the global tracking URI.

        Raises:
            mlflow.exceptions.MlflowException: If MLflow cannot look up or
                create the experiment.
        """
        mlflow.set_tracking_uri(tracking_uri)
        self.tracking_uri = tracking_uri
        self.name = name
        experiment = mlflow.get_experiment_by_name(name)
        if experiment is None:
            self.experiment_id = mlflow.create_experiment(
                name, artifact_location=artifact_location
            )
        else:
            self.experiment_id = experiment.experiment_id

        # Suffix of an artifact name -> call that logs (value, name). MLflow
        # serializes dicts and figures itself; everything else goes through a file.
        self._loggers: dict[str, Callable[[Any, str], object]] = {
            ".json": mlflow.log_dict,
            ".yaml": mlflow.log_dict,
            ".png": mlflow.log_figure,
            ".html": mlflow.log_figure,
        }
        self.register_writer(".skops", skops.io.dump)
        self.register_writer(".parquet", pd.DataFrame.to_parquet)
        self.register_writer(".csv", pd.DataFrame.to_csv)

        # Suffix of an artifact name -> call that reads the downloaded file, with
        # the options of a load call as keyword arguments. The tables are written
        # with their index, so it is read back as the index unless an option says
        # otherwise.
        self._readers: dict[str, Callable[..., Any]] = {
            ".json": lambda path, **options: json.loads(
                path.read_text(encoding="utf-8"), **options
            ),
            ".yaml": lambda path, **options: yaml.safe_load(
                path.read_text(encoding="utf-8"), **options
            ),
            ".parquet": pd.read_parquet,
            ".csv": partial(pd.read_csv, index_col=0),
            ".skops": skops.io.load,
        }

    def register_writer(
        self, suffix: str, write: Callable[[Any, Path], object]
    ) -> None:
        """Add a file format for artifacts.

        Args:
            suffix: Suffix of the artifact names to handle, such as ``".pt"``.
            write: Called as ``write(value, path)`` to create the file.

        Raises:
            ValueError: If ``suffix`` is not a single file suffix or is taken.
        """
        self._require_free_suffix(suffix, self._loggers)
        self._loggers[suffix] = partial(self._log_as_file, write)

    def register_reader(self, suffix: str, read: Callable[..., Any]) -> None:
        """Add a file format that :meth:`load` can read.

        Args:
            suffix: Suffix of the artifact names to handle, such as ``".pt"``.
            read: Called as ``read(path, **options)`` with the downloaded file and
                the options given for it to :meth:`load`; returns the loaded object.

        Raises:
            ValueError: If ``suffix`` is not a single file suffix or is taken.
        """
        self._require_free_suffix(suffix, self._readers)
        self._readers[suffix] = read

    def start_run(self, run_name: str, *, nested: bool = False) -> mlflow.ActiveRun:
        """Start a run in this experiment.

        Args:
            run_name: Name of the run.
            nested: Whether to start the run as a child of the open run.

        Returns:
            mlflow.ActiveRun: The run, usable as a context manager.

        Raises:
            RuntimeError: If ``nested`` and no run of this experiment is open.
        """
        if nested:
            self._require_open_run()
        # MLflow takes the experiment of a nested run from its global settings,
        # not from the parent, so the ID is always passed.
        return mlflow.start_run(
            experiment_id=self.experiment_id, run_name=run_name, nested=nested
        )

    def __call__(
        self,
        run_name: str,
        *,
        params: Mapping[str, Any],
        metrics: Mapping[str, float],
        artifacts: Mapping[str, Any],
    ) -> str:
        """Log one fit as a child of the open run of this experiment.

        Args:
            run_name: Name of the child run.
            params: Parameters of the child run.
            metrics: Metrics of the child run.
            artifacts: Artifact names mapped to their content. A ``pathlib.Path``
                uploads that file or folder under the name. For other values the
                suffix of the name picks the format: ``.skops`` (scikit-learn
                estimator), ``.parquet`` or ``.csv`` (DataFrame), ``.json`` or
                ``.yaml`` (dict), ``.png`` or ``.html`` (matplotlib or plotly
                figure), or one added with :meth:`register_writer`.

        Returns:
            str: The ID of the child run.

        Raises:
            RuntimeError: If no run of this experiment is open.
            ValueError: If an artifact name has no known suffix or a table is empty.
            FileNotFoundError: If a path to upload does not exist.
        """
        self._require_open_run()
        # Prepared before the run exists, so that bad input leaves no run behind.
        log_calls = [
            self._prepare_artifact(name, value) for name, value in artifacts.items()
        ]
        with self.start_run(run_name, nested=True) as child:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            for log_artifact in log_calls:
                log_artifact()
        return child.info.run_id

    def load(
        self,
        run_id: str,
        *names: str,
        options: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Load artifacts of a run of this experiment.

        Args:
            run_id: ID of the run that holds the artifacts, such as the child run
                returned when logging a fit.
            *names: Artifact names. The suffix of a name picks the format:
                ``.skops`` (scikit-learn estimator), ``.parquet`` or ``.csv``
                (DataFrame), ``.json`` or ``.yaml`` (dict), or one added with
                :meth:`register_reader`.
            options: Artifact names mapped to keyword arguments for their reader,
                such as ``{"summary.csv": {"keep_default_na": False}}``. They are
                passed on to the reader of the suffix, which can override its own
                defaults with them.

        Returns:
            dict[str, Any]: The loaded objects by name, in the order of ``names``.

        Raises:
            ValueError: If no name is given, the run belongs to another
                experiment, a name has no known suffix, or ``options`` has a name
                that was not requested.
            FileNotFoundError: If the run holds no artifact of a given name.
        """
        if not names:
            raise ValueError("Name at least one artifact to load")
        options = dict(options or {})
        # A misspelled name would otherwise leave its option unused without a trace.
        unrequested = [name for name in options if name not in names]
        if unrequested:
            raise ValueError(
                f"Options for artifacts that are not loaded: {unrequested}"
            )
        client = mlflow.MlflowClient(self.tracking_uri)
        if client.get_run(run_id).info.experiment_id != self.experiment_id:
            raise ValueError(f"Run {run_id} is not a run of experiment {self.name!r}")
        # Looked up before the first download, so that a bad name costs nothing.
        readers = [self._reader_for(name) for name in names]

        loaded = {}
        # Everything is read before the folder goes, so the objects do not depend
        # on the downloaded files.
        with TemporaryDirectory() as folder:
            for name, read in zip(names, readers):
                try:
                    downloaded = download_artifacts(
                        run_id=run_id,
                        artifact_path=name,
                        dst_path=folder,
                        tracking_uri=self.tracking_uri,
                    )
                except MlflowException as error:
                    raise FileNotFoundError(
                        f"Run {run_id} holds no artifact {name!r}"
                    ) from error
                loaded[name] = read(Path(downloaded), **options.get(name, {}))
        return loaded

    def log_figures(self, results: Mapping[str, Any]) -> dict[str, Any]:
        """Log figure-valued results to the open run and return the rest.

        Args:
            results: Names mapped to metric values or matplotlib or plotly figures.

        Returns:
            dict[str, Any]: The entries of ``results`` that are not figures.

        Raises:
            RuntimeError: If no run of this experiment is open.
        """
        # Without this check MLflow would silently start a run to hold a figure.
        self._require_open_run()
        rest = {}
        for name, value in results.items():
            if isinstance(value, Figure):
                mlflow.log_figure(value, f"{name}.png")
            elif isinstance(value, BaseFigure):
                mlflow.log_figure(value, f"{name}.html")
            else:
                rest[name] = value
        return rest

    def latest_finished_run(self, run_name: str, extra_filter: str = "") -> pd.Series:
        """Return the newest finished run of this experiment with a given name.

        Args:
            run_name: Name of the run.
            extra_filter: Appended to the MLflow filter string, so it has to start
                with ``" and "``.

        Returns:
            pd.Series: The run as a row of ``mlflow.search_runs``.

        Raises:
            ValueError: If no finished run matches.
        """
        # Unfinished runs are skipped: an interrupted study holds only a part of
        # its trials and no Pareto tags.
        runs = mlflow.search_runs(
            experiment_names=[self.name],
            filter_string=(
                f"tags.mlflow.runName = '{run_name}' "
                f"and attributes.status = 'FINISHED'{extra_filter}"
            ),
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
        if runs.empty:
            raise ValueError(f"No finished {run_name} run found; run its study first.")
        return runs.iloc[0]

    def _require_open_run(self) -> None:
        """Refuse to log unless a run of this experiment is open."""
        run = mlflow.active_run()
        if run is None or run.info.experiment_id != self.experiment_id:
            raise RuntimeError(f"Open a run of experiment {self.name!r} first")

    @staticmethod
    def _require_free_suffix(suffix: str, registered: Mapping[str, Any]) -> None:
        """Refuse anything that is not a new single file suffix."""
        if len(suffix) < 2 or Path(f"name{suffix}").suffix != suffix:
            raise ValueError(f"{suffix!r} is not a file suffix such as '.pt'")
        if suffix in registered:
            raise ValueError(f"The suffix {suffix!r} is already registered")

    def _reader_for(self, name: str) -> Callable[..., Any]:
        """Return the reader for the suffix of an artifact name."""
        suffix = Path(name).suffix
        if suffix not in self._readers:
            raise ValueError(f"Artifact {name!r} has no reader for its suffix")
        return self._readers[suffix]

    def _prepare_artifact(self, name: str, value: Any) -> Callable[[], object]:
        """Check one artifact and return the call that logs it."""
        if isinstance(value, pd.DataFrame) and value.empty:
            raise ValueError(f"Artifact {name!r} is an empty table")

        if isinstance(value, Path):
            if not value.exists():
                raise FileNotFoundError(f"Artifact {name!r}: {value} does not exist")
            elif value.is_dir():
                return partial(mlflow.log_artifacts, str(value), artifact_path=name)
            else:
                return partial(self._log_as_file, shutil.copy, value, name)
        else:
            suffix = Path(name).suffix
            if suffix not in self._loggers:
                raise ValueError(f"Artifact {name!r} has no known suffix")
            return partial(self._loggers[suffix], value, name)

    @staticmethod
    def _log_as_file(
        write: Callable[[Any, Path], object], value: Any, name: str
    ) -> None:
        """Let ``write`` create the file ``name`` and log it to the active run."""
        # The whole folder is uploaded, which keeps subfolders in the name.
        with TemporaryDirectory() as folder:
            target = Path(folder) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            write(value, target)
            mlflow.log_artifacts(folder)


def clean_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Return only the finite numeric metrics, which is what MLflow can log.

    Args:
        metrics: Names mapped to arbitrary values.

    Returns:
        dict[str, float]: The entries that convert to a finite float.
    """
    cleaned = {}
    for name, value in metrics.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            # E.g. None or per-class arrays: there is no single number to log.
            continue
        if math.isfinite(number):
            cleaned[name] = number
    return cleaned
