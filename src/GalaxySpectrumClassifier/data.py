"""Present a directory of tabular files as one indexed torch dataset.

Rows are loaded through Hugging Face ``datasets`` and split into feature and
label tensors, so any format that library can read is available to the
trainers.
"""

import glob
from collections.abc import Callable, Sequence
from copy import deepcopy
from typing import Any

import datasets
import numpy as np
import pyarrow as pa
import torch.utils.data
from datasets.formatting import get_formatter

from .utils import load_type


def _resolve_hook(hook: Callable | str | dict[str, str]) -> Callable:
    """Resolve a dataset hook import while preserving callable hooks."""
    if isinstance(hook, str):
        return load_type(hook)
    if callable(hook):
        return hook
    if isinstance(hook, dict) and hook.keys() == {"type"}:
        return load_type(hook["type"])
    raise TypeError("Dataset hooks must be callables, import paths, or type mappings")


class TabularDataset(torch.utils.data.Dataset):
    """Present a Hugging Face ``datasets`` dataset as one indexed dataset.

    Loads the ``"train"`` split of a dataset built with
    ``datasets.load_dataset``, applies the optional ``pre_filter`` and/or
    ``pre_transform`` hooks once at construction, and splits each retrieved
    sample into feature and label tensors along ``label_columns``.
    ``transform``, if given, is applied lazily each time a sample is
    retrieved.
    """

    def __init__(
        self,
        path: str | None = None,
        data_format: str = "csv",
        transform: Callable | str | dict[str, str] | None = None,
        pre_transform: Callable | str | dict[str, str] | None = None,
        pre_filter: Callable | str | dict[str, str] | None = None,
        label_columns: str | list[str] | None = None,
        squeeze_labels: bool = True,
        hf_dataset_kwargs: dict[str, Any] | None = None,
        transform_kwargs: dict[str, Any] | None = None,
        pre_filter_kwargs: dict[str, Any] | None = None,
        pre_transform_kwargs: dict[str, Any] | None = None,
    ):
        """Create a dataset from a Hugging Face ``datasets`` source.

        Args:
            path (str | None, optional): Directory holding the data files,
                globbed as ``{path}/*.{data_format}`` and passed to
                ``datasets.load_dataset`` as ``data_files``. Exactly one of
                ``path`` and ``hf_dataset_kwargs["data_files"]`` must be
                supplied. Defaults to None.
            data_format (str, optional): Loading script name passed to
                ``datasets.load_dataset`` (e.g. "csv", "parquet"), and the
                file extension globbed for under ``path``. Defaults to
                "csv".
            transform (Callable | str | dict[str, str] | None, optional):
                Callable, dotted import path, or {"type": "module.function"}
                mapping, applied lazily each time a sample is
                retrieved, after ``pre_filter`` and ``pre_transform``.
                Defaults to None.
            pre_transform (Callable | str | dict[str, str] | None, optional):
                Callable, dotted import path, or {"type": "module.function"}
                mapping, applied once to every row at
                construction. Defaults to None.
            pre_filter (Callable | str | dict[str, str] | None, optional):
                Callable, dotted import path, or {"type": "module.function"}
                mapping, applied once to every row at
                construction. Defaults to None.
            label_columns (str | list[str] | None, optional): Name of one
                target column or an ordered collection of target columns,
                used to split each retrieved sample into features and
                targets. A string produces one target column. Defaults to
                None, which treats every column as a feature and returns an
                empty target for each sample.
            squeeze_labels (bool, optional): Whether ``__getitems__`` drops
                the target tensor's trailing dimension when it has size 1
                (i.e. exactly one label column), matching the ``(n,)``
                target shape classification losses such as
                ``BCEWithLogitsLoss`` and ``CrossEntropyLoss`` require.
                Regression losses like ``MSELoss`` instead need the target
                shape to match the model's output shape (e.g. ``(n, 1)`` for
                a single regression target), so callers doing regression
                should pass ``False``. Applies to ``__getitems__`` and Arrow
                training batches. Direct ``__getitem__`` access retains the
                label dimension. Defaults to True.
            hf_dataset_kwargs (dict[str, Any] | None, optional): Additional
                keyword arguments forwarded to ``datasets.load_dataset``.
                ``data_files`` is passed through unchanged and may be used
                instead of, but not together with, ``path``.
                ``split`` is not supported because dataset splitting is owned
                by the torch/skorch training workflow. Defaults to None.
            transform_kwargs (dict[str, Any] | None, optional): Additional
                keyword arguments used when installing ``transform``.
                Defaults to None.
            pre_filter_kwargs (dict[str, Any] | None, optional): Additional
                keyword arguments used when applying ``pre_filter``.
                Defaults to None.
            pre_transform_kwargs (dict[str, Any] | None, optional):
                Additional keyword arguments used when applying
                ``pre_transform``. Defaults to None.
        """
        hf_dataset_kwargs = dict(hf_dataset_kwargs or {})
        if "split" in hf_dataset_kwargs:
            raise ValueError(
                "hf_dataset_kwargs must not contain 'split'; dataset splitting "
                "is handled by the torch/skorch training workflow"
            )

        has_data_files = "data_files" in hf_dataset_kwargs
        if path is not None and has_data_files:
            raise ValueError(
                "provide either 'path' or hf_dataset_kwargs['data_files'], not both"
            )
        if path is None and not has_data_files:
            raise ValueError("provide either 'path' or hf_dataset_kwargs['data_files']")

        if has_data_files:
            data_files = hf_dataset_kwargs.pop("data_files")
        else:
            data_files = sorted(glob.glob(f"{path}/*.{data_format}"))

        ds = datasets.load_dataset(
            data_format,
            data_files=data_files,
            **hf_dataset_kwargs,
        )

        self.label_columns = label_columns or []

        if isinstance(self.label_columns, str):
            self.label_columns = [
                label_columns,
            ]

        if pre_filter is not None:
            ds = ds.filter(_resolve_hook(pre_filter), **(pre_filter_kwargs or {}))

        if pre_transform is not None:
            ds = ds.map(_resolve_hook(pre_transform), **(pre_transform_kwargs or {}))

        _transform_kwargs = deepcopy(transform_kwargs)
        if transform:
            if (
                _transform_kwargs
                and _transform_kwargs.get("columns") is not None
                and len(_transform_kwargs["columns"]) == 0
            ):
                raise ValueError("Selected columns cannot be empty")

            if (
                _transform_kwargs
                and _transform_kwargs.get("columns") is not None
                and all(c in self.label_columns for c in _transform_kwargs["columns"])
            ):
                raise ValueError("Passed columns only contain label columns")

            self.active_transform = True
            # if we select columns, then we need to make sure the dataset knows about it to select the
            # the right ones for torch-ification
            if _transform_kwargs and _transform_kwargs.get("columns") is not None:
                _transform_kwargs["columns"] = list(
                    dict.fromkeys(
                        _transform_kwargs["columns"] + self.label_columns,
                    )
                )

            ds = ds.with_transform(
                _resolve_hook(transform), **(_transform_kwargs or {})
            )
        else:
            self.active_transform = False

        # gives us the one split there is for our cases, which comprises the entire dataset.
        # the split thing is built into hf datasets, so this is unidiomatic, but unavoidable.
        self.backend = ds["train"]

        if not self.feature_columns:
            raise ValueError("Error, feature columns cannot be empty")

        self.squeeze_labels = squeeze_labels

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "TabularDataset":
        """Create a dataset from constructor configuration.

        Args:
            cfg (dict[str, Any]): Keyword arguments forwarded to
                ``TabularDataset.__init__``.

        Returns:
            TabularDataset: The constructed dataset.
        """
        return cls(**cfg)

    @property
    def feature_columns(self) -> list[str]:
        """Return the configured feature columns in their selected order.

        With a lazy transform, this describes its input columns. The
        transform's output columns are resolved when the batch is read.
        """
        if isinstance(self.backend, datasets.IterableDataset):
            columns = self.backend.column_names
        else:
            columns = self.backend.format["columns"]
        return [column for column in columns if column not in self.label_columns]

    def reset_format(self):
        """Reset the format set with `set_format`."""
        if self.active_transform:
            raise ValueError(
                "reset_format cannot be used when a transform is active because it would erase any column selection done there"
            )
        self.backend.set_format(type="torch")

    def set_format(
        self,
        columns: list[str] | None = None,
        output_all_columns: bool = False,
        **format_kwargs: Any,
    ) -> None:
        """Wrapper around datasets.Dataset.set_format (https://huggingface.co/docs/datasets/en/package_reference/main_classes#datasets.Dataset.set_format).
        In contrast to the latter, this does not support the 'type' argument b/c we always return torch tensors via the dataset.

        Args:
            columns (list[str] | None, optional): Columns to format in the output. None means __getitem__ returns all columns (default).
            output_all_columns (bool, optional): Ignored, always set to false.
            **format_kwargs (additional keyword arguments): Keywords arguments passed to the convert function torch.tensor.
        """
        if columns is not None and len(columns) == 0:
            raise ValueError("Selected columns cannot be empty")

        if self.active_transform:
            raise ValueError(
                "set_format cannot be used when a transform is active because it would erase any column selection done there. Select columns through transform_kwargs in that case."
            )

        if columns is not None and all(c in self.label_columns for c in columns):
            raise ValueError("Passed columns only contain label columns")

        if columns is not None:
            columns = list(dict.fromkeys(columns + self.label_columns))

        self.backend.set_format(
            type="torch",
            columns=columns,
            output_all_columns=False,
            **format_kwargs,
        )

    def _compute_returned_feature_columns(self, raw: dict) -> list[str]:
        feature_columns = self.feature_columns
        configured = set(feature_columns)
        labels = set(self.label_columns)

        columns = [column for column in feature_columns if column in raw]
        columns.extend(
            column
            for column in raw
            if column not in configured and column not in labels
        )
        return columns

    def __getitem__(
        self,
        idx: int | Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retrieve one or several samples, split into features and targets.

        Args:
            idx (int | Sequence[int] | slice[int]): Position, positions, or
                slice of positions to retrieve.

        Raises:
            ValueError: If ``label_columns`` names a column that does not
                exist in the dataset.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: ``(features, targets)``.
                ``features`` stacks every column not named in
                ``label_columns``; ``targets`` stacks the ``label_columns``
                columns, never squeezed (unlike ``__getitems__``). With no
                label columns, ``targets`` has shape ``(0,)`` for one sample
                or ``(n, 0)`` for multiple samples.
        """
        return self._stack_columns(self.backend[idx])

    def _stack_columns(self, raw: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Split formatted columns into feature and label tensors."""
        x_columns = self._compute_returned_feature_columns(raw)
        X = torch.stack([torch.as_tensor(raw[c]) for c in x_columns], dim=-1).to(
            torch.float32
        )

        if self.label_columns:
            missing = [c for c in self.label_columns if c not in raw]
            if len(missing) > 0:
                raise ValueError(
                    f"Error, all given label columns must be present in return value, missing: {missing}"
                )

            y = torch.stack(
                [torch.as_tensor(raw[c]) for c in self.label_columns], dim=-1
            )
        else:
            y = X.new_empty((*X.shape[:-1], 0))
        return X, y

    def _can_prebatch_arrow(self) -> bool:
        """Check that raw lookup and column stacking preserve sample values."""
        backend = self.backend
        spec = backend.format
        dtype = spec["format_kwargs"].get("dtype")
        if (
            self.active_transform
            or backend._indices is not None
            or spec["type"] != "torch"
            or spec["output_all_columns"]
            or spec["format_kwargs"].keys() - {"dtype"}
            or ("dtype" in spec["format_kwargs"] and dtype is None)
        ):
            return False

        table = backend.data.table
        columns = dict.fromkeys(c for c in table.column_names if c in spec["columns"])
        features = self._compute_returned_feature_columns(columns)
        if not features or any(label not in columns for label in self.label_columns):
            return False

        types = {c: table.schema.field(c).type for c in columns}
        numeric_types = (pa.types.is_boolean, pa.types.is_integer, pa.types.is_floating)
        if any(
            not any(matches(field_type) for matches in numeric_types)
            or table[c].null_count
            for c, field_type in types.items()
        ):
            return False
        # Mixed inferred label dtypes can promote differently when stacked.
        return dtype is not None or any(
            all(matches(types[c]) for c in self.label_columns)
            for matches in numeric_types
        )

    def _get_arrow_batch(
        self, indices: Sequence[int], *, subset_indices: list[Sequence[int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather one training batch using the original Arrow-backed dataset."""
        for subset in subset_indices:
            indices = [subset[index] for index in indices]

        # Keep the HF backend as worker state so spawn can reopen its cache.
        backend = self.backend
        spec = backend.format
        table = backend.data.table.select(spec["columns"])
        rows = np.fromiter(indices, dtype=np.int64)
        rows[rows < 0] += table.num_rows
        formatter = get_formatter(
            "torch", features=backend.features, **spec["format_kwargs"]
        )
        X, y = self._stack_columns(formatter.format_batch(table.take(rows)))
        return X, y.squeeze(-1) if self.squeeze_labels else y

    def __getitems__(
        self, idxs: Sequence[int]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Retrieve several samples, split into features and targets.

        Args:
            idxs (Sequence[int]): Positions to retrieve.

        Raises:
            ValueError: If ``label_columns`` names a column that does not
                exist in the dataset.

        Returns:
            list[tuple[torch.Tensor, torch.Tensor]]: One
                ``(features, target)`` pair per requested position.
                ``features`` stacks
                every column not named in ``label_columns``. ``target``
                stacks the ``label_columns`` columns, squeezed to drop its
                last dimension when ``squeeze_labels`` is set and there is
                exactly one label column; when ``label_columns`` is empty,
                ``target`` is an empty one-dimensional tensor.
        """
        raw = self.backend[idxs]
        x_columns = self._compute_returned_feature_columns(raw)

        if self.label_columns:
            missing = [c for c in self.label_columns if c not in raw]
            if len(missing) > 0:
                raise ValueError(
                    f"Error, all given label columns must be present in return value, missing: {missing}"
                )
            xs = zip(*(raw[c] for c in x_columns))
            ys = zip(*(raw[c] for c in self.label_columns))
            if self.squeeze_labels:
                return [
                    (
                        torch.tensor(x, dtype=torch.float32),
                        torch.tensor(y).squeeze(-1),
                    )
                    for x, y in zip(xs, ys)
                ]
            return [
                (torch.tensor(x, dtype=torch.float32), torch.tensor(y))
                for x, y in zip(xs, ys)
            ]

        xs = zip(*(raw[c] for c in x_columns))
        return [
            (torch.tensor(x, dtype=torch.float32), torch.empty(0, dtype=torch.float32))
            for x in xs
        ]

    def __len__(self):
        """Return the total number of samples in the dataset.

        Returns:
            int: Number of samples.
        """
        return len(self.backend)
