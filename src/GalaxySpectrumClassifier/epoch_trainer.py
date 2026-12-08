"""Train torch modules in batches over repeated epochs through skorch.

:class:`EpochTrainer` accepts dataset splits at training and evaluation
time. It adds callbacks, checkpointing, early stopping, and learning-rate
scheduling on top of the shared trainer lifecycle.
"""

from ._arrow_loading import _arrow_training_loader
from .base import Trainable, TrainerProtocol
from .data import TabularDataset
from .utils import (
    load_type,
    resolve_type_kwargs,
    DEFAULT_METRICS,
    EXPORT_FORMATS,
    TASKS,
)
from skorch import (
    NeuralNetBinaryClassifier,
    NeuralNetClassifier,
    NeuralNetRegressor,
)
from skorch.helper import predefined_split
from skorch.callbacks import (
    LRScheduler,
    Checkpoint,
    TrainEndCheckpoint,
    ProgressBar,
    EpochScoring,
    EarlyStopping,
)
from skorch.dataset import unpack_data
from skorch.utils import to_numpy
from sklearn.metrics import make_scorer
from pathlib import Path
from typing import Any
from collections.abc import Callable
import yaml
import numpy as np
import torch
from torch.utils.data import Dataset

MetricSpec = dict[str, Callable[..., Any] | dict[str, Any] | bool]


class EpochTrainer(TrainerProtocol):
    """Train a neural model over repeated passes through supplied datasets.

    Legacy dataset configuration can supply default splits for training and
    evaluation. Datasets passed to either method take precedence for that call.
    """

    def __init__(
        self,
        output_path: str,
        max_epochs: int,
        batch_size: int,
        model_type: str,
        loss_type: str,
        optimizer_type: str,
        task: str,
        device: str = "cpu",
        optimizer_kwargs: dict[str, Any] | None = None,
        loss_kwargs: dict[str, Any] | None = None,
        model_args: list[Any] | None = None,
        model_kwargs: dict[str, Any] | None = None,
        calibrator_type: str | None = None,
        calibrator_args: list[Any] | None = None,
        calibrator_kwargs: dict[str, Any] | None = None,
        lr_scheduler_type: str | None = None,
        lr_scheduler_kwargs: dict[str, Any] | None = None,
        metrics: list[dict[str, Any]] | None = None,
        callbacks: list[dict[str, str | list[Any] | dict[str, Any]]] | None = None,
        train_dataset_args: list[Any] | None = None,
        train_dataset_kwargs: dict[str, Any] | None = None,
        val_dataset_args: list[Any] | None = None,
        val_dataset_kwargs: dict[str, Any] | None = None,
        test_dataset_args: list[Any] | None = None,
        test_dataset_kwargs: dict[str, Any] | None = None,
        train_loader_kwargs: dict[str, Any] | None = None,
        val_loader_kwargs: dict[str, Any] | None = None,
        seed: int = 42,
        checkpoint_kwargs: dict[str, Any] | None = None,
        end_checkpoint_kwargs: dict[str, Any] | None = None,
        progressbar: bool = True,
        progressbar_values: list[str] | None = None,
        early_stopping_kwargs: dict[str, Any] | None = None,
        export_format: str = "default",
        nclasses: int | None = None,
        validate_training_labels: bool = False,
        _allow_existing_output_path: bool = False,
        name: str | None = None,
        **additional_model_kwargs,
    ):
        """Configure model training, evaluation, saved outputs, and optional dataset defaults.

        Args:
            output_path (str): Base directory for snapshots and exports. The
                trainer uses this directory directly when ``name`` is None, or
                the ``output_path/name`` subdirectory otherwise. The final
                directory must not already exist, unless _allow_existing_output_path is set.
            max_epochs (int): Maximum number of training passes through the
                training dataset across this trainer's lifecycle, including
                any restored history after ``load_snapshot``.
            batch_size (int): Number of samples processed together.
            model_type (str): Dotted import path identifying the model class.
            loss_type (str): Dotted import path identifying the loss class.
            optimizer_type (str): Dotted import path identifying the optimizer
                class.
            task (str): One of ``"binary-classification"``,
                ``"multiclass-classification"``, or ``"regression"``.
                For legacy dataset configuration, classification defaults to
                ``squeeze_labels=True`` and regression defaults to
                ``squeeze_labels=False``, keeping a single regression target
                shaped ``(B, 1)``. An explicit ``squeeze_labels`` value in
                each ``*_dataset_kwargs`` takes precedence over this default.
            device (str, optional): Device on which model computation runs.
                Defaults to "cpu".
            optimizer_kwargs (dict[str, Any] | None, optional): Named options
                for the optimizer. Defaults to None.
            loss_kwargs (dict[str, Any] | None, optional): Named options for
                the loss. Defaults to None.
            model_args (list[Any] | None, optional): Positional arguments for
                the model class. Defaults to None.
            model_kwargs (dict[str, Any] | None, optional): Named arguments
                for the model class. Defaults to None.
            calibrator_type (str | None, optional): Import path for an optional
                model-calibration configuration. Defaults to None.
            calibrator_args (list[Any] | None, optional): Positional
                calibration arguments. Defaults to None.
            calibrator_kwargs (dict[str, Any] | None, optional): Named
                calibration arguments. Defaults to None.
            lr_scheduler_type (str | None, optional): Import path for an
                optional learning-rate schedule. Defaults to None.
            lr_scheduler_kwargs (dict[str, Any] | None, optional): Named
                learning-rate schedule options. Defaults to None.
            metrics (list[dict[str, Any]] | None, optional): Metric
                declarations. Each includes ``type`` and can include
                ``kwargs``, ``name``, ``needs_proba``, ``lower_is_better``,
                and ``use_caching``. Defaults to None.
            callbacks (list[dict[str, str | list[Any] | dict[str, Any]]] | None, optional):
                Additional callback declarations, each with ``type``
                and optional ``args`` and ``kwargs``. Defaults to None.
            train_dataset_args (list[Any] | None, optional): Positional
                arguments for the legacy training dataset. Defaults to None.
            train_dataset_kwargs (dict[str, Any] | None, optional): Named
                arguments for the legacy training dataset. Defaults to None.
            val_dataset_args (list[Any] | None, optional): Positional arguments
                for the validation dataset. Defaults to None.
            val_dataset_kwargs (dict[str, Any] | None, optional): Named
                arguments for the legacy validation dataset. Defaults to None.
            test_dataset_args (list[Any] | None, optional): Positional
                arguments for the legacy evaluation dataset. Defaults to None.
            test_dataset_kwargs (dict[str, Any] | None, optional): Named
                arguments for the legacy evaluation dataset. Defaults to None.
            train_loader_kwargs (dict[str, Any] | None, optional): Named
                options controlling training-data batching. Set
                ``prebatch_arrow=True`` to gather tensor batches directly
                from torch-formatted Arrow datasets with scalar numeric or
                boolean columns. The standard loader handles indexed views,
                active transforms, custom collation, custom batch samplers,
                worker initialization hooks, and out-of-order workers.
                Defaults to None.
            val_loader_kwargs (dict[str, Any] | None, optional): Named options
                controlling validation-data batching. ``shuffle=True`` is not
                supported because evaluation metrics require prediction order
                to match target order. Defaults to None.
            seed (int, optional): Seed for trainer-managed random state.
                Defaults to 42.
            checkpoint_kwargs (dict[str, Any] | None, optional): Named options
                for intermediate training checkpoints. Defaults to None.
            end_checkpoint_kwargs (dict[str, Any] | None, optional): Named
                options for the final training checkpoint. Defaults to None.
            progressbar (bool, optional): Whether training progress is shown.
                Defaults to True.
            progressbar_values (list[str] | None, optional): Additional metric
                names to display with progress. Defaults to None.
            early_stopping_kwargs (dict[str, Any] | None, optional): Named
                conditions for ending training early. Defaults to None.
            export_format (str, optional): Model export format. Must be one of
                the supported formats. Defaults to "default".
            nclasses (int | None, optional): Number of encoded classes for
                multiclass classification. Labels must be integer indices in
                ``range(nclasses)``. Required for multiclass classification
                and invalid for other tasks. Defaults to None.
            validate_training_labels (bool, optional): Whether or not to validate the class labels in the dataset before training
            name (str | None, optional): Experiment-name subdirectory appended
                to ``output_path``. Defaults to None.
            **additional_model_kwargs: Additional named options preserved in
                the trainer configuration for model-related use.

        Raises:
            ValueError: If the task or export format is unsupported, a model,
                loss, or optimizer type is missing, or validation batching is
                configured to shuffle samples.
            ModuleNotFoundError: If a configured import path cannot be found.
            OSError: If the output directory or configured datasets cannot be
                created or read.
        """
        if export_format not in EXPORT_FORMATS:
            raise ValueError(
                f"Unknown export format: {export_format}. Allowed formats: {EXPORT_FORMATS}"
            )

        if optimizer_type is None:
            raise ValueError("Optimizer type cannot be none")

        if loss_type is None:
            raise ValueError("Loss type cannot be none")

        if model_type is None:
            raise ValueError("Model type cannot be none")

        if task not in TASKS:
            raise ValueError(f"Unknown task {task}. Allowed tasks: {TASKS}")

        if task == "multiclass-classification":
            if nclasses is None:
                raise ValueError("nclasses is required for multiclass classification")
            if (
                not isinstance(nclasses, int)
                or isinstance(nclasses, bool)
                or nclasses < 2
            ):
                raise ValueError("nclasses must be an integer of at least 2")
        elif nclasses is not None:
            raise ValueError("nclasses is only valid for multiclass classification")

        if val_loader_kwargs is not None and val_loader_kwargs.get("shuffle"):
            raise ValueError(
                "val_loader_kwargs cannot set shuffle=True because evaluation "
                "metrics require predictions and targets in the same order"
            )

        # construct config again from args
        self.config = {
            "output_path": output_path,
            "max_epochs": max_epochs,
            "batch_size": batch_size,
            "model_type": model_type,
            "loss_type": loss_type,
            "optimizer_type": optimizer_type,
            "task": task,
            "device": device,
            "optimizer_kwargs": optimizer_kwargs,
            "loss_kwargs": loss_kwargs,
            "model_args": model_args,
            "model_kwargs": model_kwargs,
            "calibrator_type": calibrator_type,
            "calibrator_args": calibrator_args,
            "calibrator_kwargs": calibrator_kwargs,
            "lr_scheduler_type": lr_scheduler_type,
            "lr_scheduler_kwargs": lr_scheduler_kwargs,
            "metrics": metrics,
            "callbacks": callbacks,
            "train_dataset_args": train_dataset_args,
            "train_dataset_kwargs": train_dataset_kwargs,
            "val_dataset_args": val_dataset_args,
            "val_dataset_kwargs": val_dataset_kwargs,
            "test_dataset_args": test_dataset_args,
            "test_dataset_kwargs": test_dataset_kwargs,
            "train_loader_kwargs": train_loader_kwargs,
            "val_loader_kwargs": val_loader_kwargs,
            "seed": seed,
            "checkpoint_kwargs": checkpoint_kwargs,
            "end_checkpoint_kwargs": end_checkpoint_kwargs,
            "progressbar": progressbar,
            "progressbar_values": progressbar_values,
            "early_stopping_kwargs": early_stopping_kwargs,
            "export_format": export_format,
            "nclasses": nclasses,
            "name": name,
            **additional_model_kwargs,
        }
        self.task = task
        self.nclasses = nclasses
        self.validate_training_labels = validate_training_labels
        self.output_path = Path(output_path)
        if name:
            self.output_path = self.output_path / name
        self.output_path = self.output_path.resolve()
        self.output_path.mkdir(parents=True, exist_ok=_allow_existing_output_path)

        # set rng
        self.seed = seed
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.train_ds: Dataset | None = self._build_legacy_dataset(
            train_dataset_args, train_dataset_kwargs
        )
        self.val_ds: Dataset | None = self._build_legacy_dataset(
            val_dataset_args, val_dataset_kwargs
        )
        self.test_ds: Dataset | None = self._build_legacy_dataset(
            test_dataset_args, test_dataset_kwargs
        )

        # Metrics come first: _build_callbacks turns each one into an
        # EpochScoring callback, and build_model in turn needs the finished
        # callback list to hand to the net.
        used_metrics = metrics if metrics is not None else DEFAULT_METRICS[task]
        self.metrics = self._build_metrics(used_metrics)

        self.callbacks = self._build_callbacks(
            callbacks=callbacks,
            lr_scheduler_type=lr_scheduler_type,
            lr_scheduler_kwargs=lr_scheduler_kwargs,
            checkpoint_kwargs=checkpoint_kwargs,
            progressbar=progressbar,
            progressbar_values=progressbar_values,
            early_stopping_kwargs=early_stopping_kwargs,
            end_checkpoint_kwargs=end_checkpoint_kwargs,
        )

        self.model = self.build_model(
            model_type,
            model_args,
            model_kwargs,
            calibrator_type,
            calibrator_args,
            calibrator_kwargs,
            loss_type=loss_type,
            loss_kwargs=loss_kwargs,
            optimizer_type=optimizer_type,
            optimizer_kwargs=optimizer_kwargs,
            train_loader_kwargs=train_loader_kwargs,
            val_loader_kwargs=val_loader_kwargs,
            max_epochs=max_epochs,
            batch_size=batch_size,
            device=device,
            train_split=(
                predefined_split(self.val_ds) if self.val_ds is not None else None
            ),
            callbacks=self.callbacks,
            nclasses=nclasses,
        )
        self.model.initialize()

    def _build_legacy_dataset(
        self, args: list[Any] | None, kwargs: dict[str, Any] | None
    ) -> TabularDataset | None:
        """Build a default split from legacy constructor settings if supplied."""
        if args is None and kwargs is None:
            return None

        # Regression needs to retain the target column dimension for losses
        # such as MSELoss. Classification expects a scalar label per sample.
        options = {
            "squeeze_labels": self.task != "regression",
            **(kwargs or {}),
        }
        return TabularDataset(*(args or []), **options)

    def _build_metrics(self, specs: list[dict[str, Any]]) -> list[MetricSpec]:
        """Validate and resolve configured metric declarations.

        Args:
            specs (list[dict[str, Any]]): Metric declarations using the
                ``metrics`` constructor format.

        Returns:
            list[MetricSpec]: Resolved metric declarations in input order.

        Raises:
            KeyError: If a declaration has no ``type`` entry.
            ValueError: If a declaration uses unsupported ``args`` or a
                duplicate metric name.
            ModuleNotFoundError: If a metric import path cannot be found.
        """
        metrics: list[MetricSpec] = []
        names: set[str] = set()
        for spec in specs:
            if "args" in spec:
                raise ValueError(
                    "Metric specs do not support 'args'; pass metric options "
                    "through 'kwargs'."
                )
            metric_fn = load_type(spec["type"])
            # Only used as the default result key below, see `name`.
            metric_name = spec["type"].rsplit(".", 1)[-1]
            # `or {}` also catches an explicit `None` in the config, not just
            # a missing key.
            kwargs = spec.get("kwargs") or {}
            needs_proba = spec.get("needs_proba", False)
            # Both are EpochScoring settings rather than metric arguments, so
            # they sit next to `needs_proba` and stay out of `kwargs` -
            # everything in `kwargs` gets splatted into the metric itself.
            lower_is_better = spec.get("lower_is_better", False)
            use_caching = spec.get("use_caching", True)
            # Falls back to the metric's own name so results are keyed
            # sensibly even when the caller doesn't set `name` explicitly.
            name = spec.get("name", metric_name)
            if name in names:
                raise ValueError(f"Duplicate metric name: {name}")
            names.add(name)
            metrics.append(
                {
                    "name": name,
                    "callable": metric_fn,
                    "kwargs": kwargs,
                    "needs_proba": needs_proba,
                    "lower_is_better": lower_is_better,
                    "use_caching": use_caching,
                }
            )
        return metrics

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "EpochTrainer":
        """Create a trainer from constructor configuration.

        Args:
            cfg (dict[str, Any]): Values accepted by ``__init__``.

        Returns:
            EpochTrainer: A trainer configured from ``cfg``.

        Raises:
            TypeError: If required configuration values are missing.
            ValueError: If configuration values are invalid.
        """
        return cls(**cfg)

    def _build_callbacks(
        self,
        callbacks: list[dict[str, str | list[Any] | dict[str, Any]]] | None = None,
        lr_scheduler_type: str | None = None,
        lr_scheduler_kwargs: dict[str, Any] | None = None,
        checkpoint_kwargs: dict[str, Any] | None = None,
        progressbar: bool = True,
        progressbar_values: list[str] | None = None,
        early_stopping_kwargs: dict[str, Any] | None = None,
        end_checkpoint_kwargs: dict[str, Any] | None = None,
    ) -> list[Any]:
        """Create the configured training callbacks and metric observers.

        Args:
            callbacks: Additional callback declarations, each with an import
                path and optional positional and named arguments. Defaults to
                None.
            lr_scheduler_type: Import path for an optional learning-rate
                schedule. Defaults to None.
            lr_scheduler_kwargs: Named learning-rate schedule options.
                Defaults to None.
            checkpoint_kwargs: Named options for intermediate checkpoints.
                The trainer owns ``dirname`` and ``load_best``. Defaults to
                None.
            progressbar: Whether to report training progress. Defaults to True.
            progressbar_values: Additional metric names to include in progress
                reporting. Defaults to None.
            early_stopping_kwargs: Named conditions for ending training early.
                Defaults to None.
            end_checkpoint_kwargs: Named options for the final checkpoint.
                Defaults to None.

        Returns:
            list[Any]: Configured callbacks in execution order.

        Raises:
            KeyError: If an additional callback declaration has no ``type``.
            ValueError: If checkpoint declarations override trainer-owned
                options.
            ModuleNotFoundError: If a callback or schedule import path cannot
                be found.
        """
        cbs = []
        if callbacks is not None:
            for callback_dict in callbacks:
                c_t = load_type(callback_dict["type"])
                c_kwargs = resolve_type_kwargs(callback_dict.get("kwargs", {}))
                c_args = callback_dict.get("args", [])

                cbs.append(c_t(*c_args, **c_kwargs))

        ## get learning rate scheduler if it's given
        if lr_scheduler_type is not None:
            # `policy` takes the scheduler class itself (or its bare name);
            # str(cls) would hand skorch "<class '...StepLR'>".
            lr_callback = LRScheduler(
                policy=load_type(lr_scheduler_type),
                **resolve_type_kwargs(lr_scheduler_kwargs or {}),
            )

            cbs.append(lr_callback)

        # Metrics must precede checkpointing: the best checkpoint saves history
        # and restores it after training, so it must include the epoch scores.
        for metric in self.metrics:
            scorer = make_scorer(
                metric["callable"],
                response_method=(
                    "predict_proba" if metric["needs_proba"] else "predict"
                ),
                **metric["kwargs"],
            )
            metric_callback = EpochScoring(
                scoring=scorer,
                lower_is_better=metric["lower_is_better"],
                on_train=False,
                name=metric["name"],
                use_caching=metric["use_caching"],
            )
            cbs.append(metric_callback)

        # set up checkpointing
        chkpt_kwargs = resolve_type_kwargs(checkpoint_kwargs or {})
        checkpoint_owned = {"dirname", "load_best"} & chkpt_kwargs.keys()
        if checkpoint_owned:
            raise ValueError(
                "checkpoint_kwargs cannot set trainer-owned option(s): "
                f"{sorted(checkpoint_owned)}"
            )
        chkpt_kwargs["load_best"] = True
        chkpt_kwargs["dirname"] = self.output_path / "snapshots"
        chkpt_callback = Checkpoint(**chkpt_kwargs)
        cbs.append(chkpt_callback)

        # build progress bar callback
        if progressbar:
            cb_progress = ProgressBar(
                batches_per_epoch="auto",
                detect_notebook=True,
                postfix_keys=["train_loss", "valid_loss"] + (progressbar_values or []),
            )

            cbs.append(cb_progress)

        # add train_end checkpoint
        end_chkpt_kwargs = resolve_type_kwargs(end_checkpoint_kwargs or {})
        if "dirname" in end_chkpt_kwargs:
            raise ValueError(
                "end_checkpoint_kwargs cannot set trainer-owned option(s): ['dirname']"
            )
        end_chkpt_kwargs["dirname"] = self.output_path / "snapshots"
        trainend_chkpt_callback = TrainEndCheckpoint(**end_chkpt_kwargs)
        cbs.append(trainend_chkpt_callback)

        # add early stopping
        if early_stopping_kwargs is not None:
            early_stopping_kwgs = resolve_type_kwargs(early_stopping_kwargs)
            early_stopping_cb = EarlyStopping(**early_stopping_kwgs)
            cbs.append(early_stopping_cb)

        return cbs

    def build_model(
        self,
        type: str,
        args: list[Any] | None = None,
        kwargs: dict[str, Any] | None = None,
        calibrator_type: str | None = None,
        calibrator_args: list[Any] | None = None,
        calibrator_kwargs: dict[str, Any] | None = None,
        *,
        loss_type: str,
        loss_kwargs: dict[str, Any] | None = None,
        optimizer_type: str | None = None,
        optimizer_kwargs: dict[str, Any] | None = None,
        train_loader_kwargs: dict[str, Any] | None = None,
        val_loader_kwargs: dict[str, Any] | None = None,
        max_epochs: int | None = None,
        batch_size: int | None = None,
        device: str = "cpu",
        train_split: Any = None,
        callbacks: list[Any] | None = None,
        nclasses: int | None = None,
    ) -> Trainable:
        """Construct the configured neural model and its training interface.

        Args:
            type (str): Dotted import path identifying the model class.
            args (list[Any] | None, optional): Positional model-construction
                arguments. Defaults to None.
            kwargs (dict[str, Any] | None, optional): Named model-construction
                arguments. Defaults to None.
            calibrator_type (str | None, optional): Reserved calibration
                configuration. It is accepted for interface compatibility but
                does not change the returned model. Defaults to None.
            calibrator_args (list[Any] | None, optional): Reserved positional
                calibration arguments. Defaults to None.
            calibrator_kwargs (dict[str, Any] | None, optional): Reserved named
                calibration arguments. Defaults to None.
            loss_type (str): Dotted import path identifying the training loss.
            loss_kwargs (dict[str, Any] | None, optional): Named loss options.
                Defaults to None.
            optimizer_type (str | None, optional): Dotted import path
                identifying the optimizer. Defaults to None.
            optimizer_kwargs (dict[str, Any] | None, optional): Named optimizer
                options. Defaults to None.
            train_loader_kwargs (dict[str, Any] | None, optional): Named
                training-batching options, including the ``prebatch_arrow``
                opt-in for supported torch-formatted Arrow datasets.
                Defaults to None.
            val_loader_kwargs (dict[str, Any] | None, optional): Named
                validation-batching options. Defaults to None.
            max_epochs (int | None, optional): Maximum training passes.
                Defaults to None.
            batch_size (int | None, optional): Samples per batch. Defaults to
                None.
            device (str, optional): Device for model computation. Defaults to
                "cpu".
            train_split (Any, optional): Validation data selection used during
                training. Defaults to None.
            callbacks (list[Any] | None, optional): Training callbacks.
                Defaults to None.
            nclasses (int | None, optional): Number of encoded classes for
                a multiclass classifier. Defaults to None.

        Raises:
            ValueError: If ``self.task`` is unsupported.
            ModuleNotFoundError: If a model, loss, or optimizer import path
                cannot be found.

        Returns:
            Trainable: A newly constructed trainable neural model.
        """
        # build model type
        skorch_modeltype = None

        if self.task == "binary-classification":
            skorch_modeltype = NeuralNetBinaryClassifier
        elif self.task == "multiclass-classification":
            skorch_modeltype = NeuralNetClassifier
        elif self.task == "regression":
            skorch_modeltype = NeuralNetRegressor
        else:
            raise ValueError(
                "Task unknown, must be one of binary-classification, "
                f"multiclass-classification, regression - got {self.task!r}"
            )

        criterion_t = load_type(loss_type)
        criterion_kwargs = {}

        for k, kwg in resolve_type_kwargs(loss_kwargs or {}).items():
            criterion_kwargs[f"criterion__{k}"] = kwg

        optim_t = load_type(optimizer_type)
        optim_kwargs = {}
        # add key indicator
        for k, kwg in resolve_type_kwargs(optimizer_kwargs or {}).items():
            optim_kwargs[f"optimizer__{k}"] = kwg

        train_options = dict(train_loader_kwargs or {})
        prebatch_arrow = train_options.pop("prebatch_arrow", False)
        iterator_train_kwargs = {}
        for k, kwg in resolve_type_kwargs(train_options).items():
            iterator_train_kwargs[f"iterator_train__{k}"] = kwg

        iterator_val_kwargs = {}
        for k, kwg in resolve_type_kwargs(val_loader_kwargs or {}).items():
            iterator_val_kwargs[f"iterator_valid__{k}"] = kwg

        model_t = load_type(type)
        module = model_t(*(args or []), **(resolve_type_kwargs(kwargs or {})))
        skorch_kwargs = {}
        if prebatch_arrow:
            skorch_kwargs["iterator_train"] = _arrow_training_loader
        if self.task == "multiclass-classification":
            skorch_kwargs["classes"] = range(nclasses)

        # build model
        net = skorch_modeltype(
            module,
            criterion=criterion_t,
            max_epochs=max_epochs,
            **criterion_kwargs,
            optimizer=optim_t,
            **optim_kwargs,
            **iterator_train_kwargs,
            **iterator_val_kwargs,
            batch_size=batch_size,
            device=device,
            train_split=train_split,
            callbacks=callbacks,
            **skorch_kwargs,
        )

        # build calibrators: TODO

        return net

    def _validate_training_labels(self, data: Dataset) -> None:
        """Validate the encoded classification labels before fitting."""
        if self.task == "regression":
            return

        labels = np.asarray(
            [to_numpy(data[index][1]) for index in range(len(data))]
        ).reshape(-1)
        try:
            numeric = labels.astype(np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "classification labels must be integer indices starting at 0"
            ) from error
        if not np.all(np.isfinite(numeric)) or not np.all(numeric == np.floor(numeric)):
            raise ValueError(
                "classification labels must be integer indices starting at 0"
            )

        encoded = numeric.astype(np.int64)
        if self.task == "binary-classification":
            if not np.all((encoded >= 0) & (encoded <= 1)):
                raise ValueError("binary class indices must be 0 or 1")
        elif not np.all((encoded >= 0) & (encoded < self.nclasses)):
            raise ValueError(
                f"multiclass class indices must be between 0 and {self.nclasses - 1}"
            )

    def train(
        self,
        train_data: Dataset | None = None,
        validation_data: Dataset | None = None,
    ) -> Trainable:
        """Fit for the remaining epochs using the supplied datasets.

        Args:
            train_data (Dataset | None, optional): Training samples and
                targets. Defaults to the legacy training split if configured.
            validation_data (Dataset | None, optional): Samples and targets
                used for validation each epoch. Defaults to the legacy
                validation split if configured.

        Returns:
            Trainable: The fitted model.

        Raises:
            ValueError: If either split is missing or training labels are
                incompatible with the configured task.
        """
        if train_data is None:
            train_data = self.train_ds
        if train_data is None:
            raise ValueError("Pass train_data or configure a legacy training dataset.")

        if validation_data is None:
            validation_data = self.val_ds
        if validation_data is None:
            raise ValueError(
                "Pass validation_data or configure a legacy validation dataset."
            )

        if self.validate_training_labels:
            self._validate_training_labels(train_data)
        max_epochs = self.config["max_epochs"]
        completed_epochs = len(self.model.history)
        remaining_epochs = max_epochs - completed_epochs
        if remaining_epochs <= 0:
            return self.model

        configured_max_epochs = self.model.max_epochs
        configured_split = self.model.train_split
        # Bind validation for this call so explicit datasets do not become
        # defaults or keep a reference after training completes.
        self.model.set_params(
            max_epochs=remaining_epochs,
            train_split=predefined_split(validation_data),
        )
        try:
            self.model.fit(train_data, y=None)
        finally:
            self.model.set_params(
                max_epochs=configured_max_epochs, train_split=configured_split
            )
        return self.model

    def evaluate(self, data: Dataset | None = None) -> dict[str, float]:
        """Evaluate the current model against the supplied dataset.

        Args:
            data (Dataset | None, optional): Samples and targets to score.
                Defaults to the legacy evaluation split if configured.

        Returns:
            dict[str, float]: Mapping from configured metric names to scores.

        Raises:
            ValueError: If the evaluation dataset is missing or a probability
                metric is incompatible with the task or the model output.
        """
        if data is None:
            data = self.test_ds
        if data is None:
            raise ValueError(
                "Pass an evaluation dataset or configure a legacy default."
            )

        needs_proba = any(metric["needs_proba"] for metric in self.metrics)
        if needs_proba and self.task == "regression":
            raise ValueError(
                "A metric with needs_proba=True is configured, but "
                "task='regression' has no predict_proba output."
            )

        y_pred, y_proba, y = self._predict_eval_dataset(data)

        if needs_proba:
            if self.task == "binary-classification":
                if y_proba.shape[1] != 2:
                    raise ValueError(
                        "task='binary-classification' but predict_proba "
                        f"returned {y_proba.shape[1]} columns."
                    )
                # Standard sklearn binary-classification metrics (roc_auc_score,
                # log_loss, average_precision_score, ...) expect the positive
                # class's probability as a 1D array, not the full 2-column matrix.
                y_proba = y_proba[:, 1]
            # else: task == "multiclass-classification" - pass the full
            # (n_samples, class_count) matrix through unchanged, since that's
            # the shape multiclass-aware metrics (e.g. roc_auc_score with
            # multi_class="ovr") expect.

        results: dict[str, float] = {}
        for metric in self.metrics:
            predictions = y_proba if metric["needs_proba"] else y_pred
            results[metric["name"]] = metric["callable"](
                y, predictions, **metric["kwargs"]
            )

        return results

    def _predict_eval_dataset(
        self, data: Dataset
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """Predict evaluation samples while keeping each batch's labels aligned."""
        if not hasattr(self.model, "get_iterator"):
            # Test doubles and sklearn-like stand-ins can still use the simpler
            # public API; real skorch nets take the single-pass path below.
            y_pred = self.model.predict(data)
            y_proba = None
            if any(metric["needs_proba"] for metric in self.metrics):
                y_proba = self.model.predict_proba(data)
            y = np.array([data[index][1] for index in range(len(data))])
            return y_pred, y_proba, y

        nonlin = self.model._get_predict_nonlinearity()
        y_pred_batches = []
        y_proba_batches = []
        y_batches = []
        needs_proba = any(metric["needs_proba"] for metric in self.metrics)
        for batch in self.model.get_iterator(data, training=False):
            _, batch_y = unpack_data(batch)
            batch_pred = self.model.evaluation_step(batch, training=False)
            batch_pred = batch_pred[0] if isinstance(batch_pred, tuple) else batch_pred
            batch_proba = nonlin(batch_pred)
            batch_proba_np = to_numpy(batch_proba)
            y_proba_batches.append(batch_proba_np)
            if self.task == "binary-classification":
                y_pred_batches.append(
                    (batch_proba_np[:, 1] > self.model.threshold).astype("uint8")
                )
            elif self.task == "multiclass-classification":
                y_pred_batches.append(batch_proba_np.argmax(axis=1))
            else:
                y_pred_batches.append(batch_proba_np)
            y_batches.append(to_numpy(batch_y))

        y_pred = np.concatenate(y_pred_batches, 0)
        y_proba = np.concatenate(y_proba_batches, 0) if needs_proba else None
        y = np.concatenate(
            [np.asarray(batch).reshape(len(batch), -1) for batch in y_batches],
            0,
        )
        if y.shape[1] == 1:
            y = y[:, 0]
        return y_pred, y_proba, y

    def save_snapshot(self, path: str) -> None:
        """Save trainer configuration and resumable training state together.

        Args:
            path (str): Directory name relative to ``output_path``.

        Raises:
            OSError: If the snapshot cannot be written.
            yaml.YAMLError: If the saved configuration contains values that
                cannot be represented safely.
        """
        directory = self.output_path / Path(path)
        directory.mkdir(parents=True, exist_ok=True)

        # dumpy yaml config
        with open(directory / "config.yaml", "w") as f:
            yaml.safe_dump(self.config, f)

        self.model.save_params(
            f_params=directory / "params.pt",
            f_optimizer=directory / "optimizer.pt",
            f_criterion=directory / "criterion.pt",
            f_history=directory / "history.json",
        )

    @classmethod
    def load_snapshot(cls, path: str, save_to: str | None = None) -> "TrainerProtocol":
        """Restore a trainer with the saved model and training state.

        Args:
            path (str): Directory containing a saved snapshot.
            save_to (str | None, optional): Replacement base output directory
                for artifacts produced by the restored trainer. The snapshot's
                ``name`` is still appended when set. If omitted, the saved
                output path is reused. Defaults to None. The replacement's
                final output directory must not already exist.

        Returns:
            TrainerProtocol: A trainer restored from the snapshot.

        Raises:
            FileNotFoundError: If required snapshot files are absent.
            ValueError: If the saved configuration is invalid.
        """
        # load config
        directory = Path(path)
        with open(directory / "config.yaml") as f:
            config = yaml.safe_load(f)

        load_path = Path(path).resolve()

        if save_to:
            config["output_path"] = save_to
        else:
            config["_allow_existing_output_path"] = True

        # build trainer from config
        trainer = cls.from_config(config)

        trainer.model.load_params(
            f_params=load_path / "params.pt",
            f_optimizer=load_path / "optimizer.pt",
            f_criterion=load_path / "criterion.pt",
            f_history=load_path / "history.json",
        )
        # A later train() calls fit(), which otherwise cold-starts and discards
        # this restored module, optimizer, and history.
        trainer.model.set_params(warm_start=True)

        return trainer

    def export_model(self, path: str) -> None:
        """Export the trained model without resumable trainer state.

        Args:
            path (str): Directory name relative to ``output_path``.

        Raises:
            ValueError: If the configured export format is unsupported.
            OSError: If the export files cannot be written.
        """
        directory = self.output_path / Path(path)
        directory.mkdir(parents=True, exist_ok=True)

        export_format = self.config["export_format"]
        net_type = type(self.model)
        with open(directory / "model.yaml", "w") as f:
            yaml.dump(
                {
                    "net_type": f"{net_type.__module__}.{net_type.__qualname__}",
                    "model_type": self.config["model_type"],
                    "model_args": self.config["model_args"],
                    "model_kwargs": self.config["model_kwargs"],
                    "device": self.config["device"],
                    "criterion_type": self.config["loss_type"],
                    "criterion_kwargs": self.config["loss_kwargs"],
                    "export_format": export_format,
                },
                f,
            )

        # An export must not capture train-mode behaviour such as active
        # dropout or batchnorm still updating its running stats, and must not
        # leave the module in a different mode than it found it in either.
        module = self.model.module_
        was_training = module.training
        module.eval()
        try:
            if export_format == "default":
                self.model.save_params(f_params=directory / "params.pt")
            elif export_format == "pt":
                # The manifest reconstructs the architecture, leaving this
                # artifact as weights that torch.load can safely restrict.
                torch.save(module.state_dict(), directory / "model.pt")
            else:
                raise ValueError(
                    f"Unknown export format: {export_format}. "
                    f"Allowed formats: {EXPORT_FORMATS}"
                )
        finally:
            module.train(was_training)
