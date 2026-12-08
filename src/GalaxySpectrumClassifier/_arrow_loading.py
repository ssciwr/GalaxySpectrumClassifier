"""Opt-in training loader that collates row indices into Arrow batches."""

from functools import partial
from typing import Any

from torch.utils.data import DataLoader, Dataset, Subset

from .data import TabularDataset


def _arrow_training_loader(dataset: Dataset, **kwargs: Any) -> DataLoader:
    """Gather Arrow batches in the order selected by PyTorch's sampler."""
    loader = DataLoader(dataset, **kwargs)
    if (
        loader.batch_size is None
        or kwargs.get("collate_fn") is not None
        or kwargs.get("worker_init_fn") is not None
        or (loader.num_workers > 0 and not loader.in_order)
    ):
        return loader

    base = dataset
    subsets = []
    while type(base) is Subset:
        subsets.append(base.indices)
        base = base.dataset
    if type(base) is not TabularDataset or not base._can_prebatch_arrow():
        return loader

    for option in ("batch_size", "shuffle", "sampler", "batch_sampler", "drop_last"):
        kwargs.pop(option, None)
    return DataLoader(
        range(len(dataset)),
        batch_sampler=loader.batch_sampler,
        collate_fn=partial(base._get_arrow_batch, subset_indices=subsets),
        **kwargs,
    )
