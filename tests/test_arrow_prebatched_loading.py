"""Contract tests for the opt-in Arrow training iterator."""

from random import Random

import numpy as np
import pytest
import torch
from skorch.callbacks import Callback
from torch.utils.data import DataLoader, Subset

from GalaxySpectrumClassifier.data import TabularDataset
from GalaxySpectrumClassifier.epoch_trainer import EpochTrainer


class _RecordBatches(Callback):
    """Capture the batches skorch receives for each phase of an epoch."""

    def __init__(self, batches):
        self.batches = batches

    def on_batch_begin(self, net, batch, training, **kwargs):
        self.batches[training].append(tuple(tensor.clone() for tensor in batch))


@pytest.fixture
def spectra_csv(tmp_path):
    """Write distinct feature and label values to a small CSV."""
    path = tmp_path / "spectra.csv"
    path.write_text(
        "flux,width,source,group\n"
        "-1.0,11.0,0,2\n"
        "2.0,12.0,1,3\n"
        "-3.0,13.0,0,4\n"
        "4.0,14.0,1,5\n"
        "-5.0,15.0,0,6\n"
        "6.0,16.0,1,7\n"
        "-7.0,17.0,0,8\n"
        "8.0,18.0,1,9\n"
    )
    return path


def _dataset(csv_path, cache_dir, **kwargs):
    """Load the fixture through the ordinary CSV dataset constructor."""
    return TabularDataset(
        hf_dataset_kwargs={"data_files": str(csv_path), "cache_dir": str(cache_dir)},
        **kwargs,
    )


def _trainer(output_path, **overrides):
    """Build a CPU trainer using the public configuration entry point."""
    return EpochTrainer.from_config(
        {
            "output_path": str(output_path),
            "max_epochs": 1,
            "batch_size": 2,
            "model_type": "torch.nn.Linear",
            "model_args": [2, 1],
            "loss_type": "torch.nn.BCEWithLogitsLoss",
            "optimizer_type": "torch.optim.SGD",
            "task": "binary-classification",
            "progressbar": False,
            "seed": 42,
            **overrides,
        }
    )


def _assert_same_batches(actual, expected):
    """Compare batch counts, values, shapes, and dtypes exactly."""
    for (actual_x, actual_y), (expected_x, expected_y) in zip(
        actual, expected, strict=True
    ):
        torch.testing.assert_close(actual_x, expected_x, rtol=0, atol=0)
        torch.testing.assert_close(actual_y, expected_y, rtol=0, atol=0)


def test_arrow_training_iterator_works_with_fresh_and_reopened_cache(
    tmp_path, spectra_csv, monkeypatch
):
    cache_dir = tmp_path / "arrow-cache"
    cache_dir.mkdir()
    assert not list(cache_dir.iterdir())
    trainer = _trainer(
        tmp_path / "run",
        train_loader_kwargs={"prebatch_arrow": True, "sampler": [5, 1, 5]},
    )

    def reject_hf_lookup(*args):
        pytest.fail("The Arrow iterator must bypass Hugging Face row lookup")

    def load_batches():
        dataset = _dataset(spectra_csv, cache_dir, label_columns="source")
        dataset.set_format(columns=["width", "flux"], dtype=torch.float32)
        with monkeypatch.context() as patch:
            patch.setattr(type(dataset.backend), "__getitem__", reject_hf_lookup)
            batches = list(trainer.model.get_iterator(dataset, training=True))
        assert dataset.backend.format["type"] == "torch"
        return dataset.backend.cache_files, batches

    cold_cache_files, cold_batches = load_batches()
    warm_cache_files, warm_batches = load_batches()

    assert cold_cache_files
    assert cold_cache_files == warm_cache_files
    _assert_same_batches(
        cold_batches,
        [
            (torch.tensor([[16.0, 6.0], [12.0, 2.0]]), torch.tensor([1.0, 1.0])),
            (torch.tensor([[16.0, 6.0]]), torch.tensor([1.0])),
        ],
    )
    _assert_same_batches(warm_batches, cold_batches)


@pytest.mark.parametrize("seed", [4, 17, 91])
@pytest.mark.parametrize(
    ("labels", "squeeze_labels", "format_kwargs", "target_shape", "target_dtype"),
    [
        (None, True, {}, (1, 0), torch.float32),
        ("source", True, {}, (1,), torch.int64),
        ("source", False, {"dtype": torch.float64}, (1, 1), torch.float64),
        (["group", "source"], True, {}, (1, 2), torch.int64),
    ],
)
def test_arrow_training_batches_match_default_loader(
    tmp_path,
    spectra_csv,
    seed,
    labels,
    squeeze_labels,
    format_kwargs,
    target_shape,
    target_dtype,
):
    dataset = _dataset(
        spectra_csv,
        tmp_path / "cache",
        label_columns=labels,
        squeeze_labels=squeeze_labels,
    )
    dataset.set_format(columns=["width", "flux"], **format_kwargs)
    rng = Random(seed)
    # A non-contiguous batch with a duplicate, additional generated indices,
    # and a one-row final batch.
    first, second = rng.sample(range(0, len(dataset), 2), 2)
    indices = [first, second, first, *rng.choices(range(len(dataset)), k=4)]
    trainer = _trainer(
        tmp_path / "run",
        batch_size=3,
        train_loader_kwargs={"prebatch_arrow": True, "sampler": indices},
    )

    loader = trainer.model.get_iterator(dataset, training=True)
    batches = list(loader)
    _assert_same_batches(batches, DataLoader(dataset, batch_size=3, sampler=indices))
    assert batches[-1][0].shape == (1, 2)
    assert batches[-1][0].dtype == torch.float32
    assert batches[-1][1].shape == target_shape
    assert batches[-1][1].dtype == target_dtype


def _scale_flux(batch):
    """Change the returned flux without rewriting the Arrow column."""
    return {**batch, "flux": [value * 10 for value in batch["flux"]]}


@pytest.mark.parametrize("format_kwargs", [{}, {"dtype": torch.int64}])
def test_arrow_batches_accept_float32_rounding_for_integer_features(
    tmp_path, spectra_csv, monkeypatch, format_kwargs
):
    spectra_csv.write_text(f"flux,source\n{2**62 + 2**38 + 1},0\n1,1\n")
    dataset = _dataset(spectra_csv, tmp_path / "cache", label_columns="source")
    dataset.set_format(**format_kwargs)
    expected_x, expected_y = next(iter(DataLoader(dataset, batch_size=2)))
    trainer = _trainer(tmp_path / "run", train_loader_kwargs={"prebatch_arrow": True})

    def reject_hf_lookup(*args):
        pytest.fail("Integer features should use direct Arrow lookup")

    monkeypatch.setattr(type(dataset.backend), "__getitem__", reject_hf_lookup)
    x, y = next(iter(trainer.model.get_iterator(dataset, training=True)))

    torch.testing.assert_close(
        x, expected_x, rtol=torch.finfo(torch.float32).eps, atol=0
    )
    torch.testing.assert_close(y, expected_y, rtol=0, atol=0)


@pytest.mark.parametrize("fallback", ["indexed_view", "transform", "numpy_format"])
def test_arrow_opt_in_keeps_standard_loader_for_unsupported_datasets(
    tmp_path, spectra_csv, fallback
):
    dataset = _dataset(
        spectra_csv,
        tmp_path / "cache",
        label_columns="source",
        transform=_scale_flux if fallback == "transform" else None,
    )
    if fallback == "indexed_view":
        dataset.set_format(columns=["flux", "width"])
        dataset.backend = dataset.backend.select([5, 1, 7, 0])
    elif fallback == "numpy_format":
        dataset.backend.set_format("numpy", columns=["flux", "width", "source"])

    indices = [3, 0, 2]
    trainer = _trainer(
        tmp_path / "run",
        train_loader_kwargs={"prebatch_arrow": True, "sampler": indices},
    )

    loader = trainer.model.get_iterator(dataset, training=True)
    _assert_same_batches(loader, DataLoader(dataset, batch_size=2, sampler=indices))


@pytest.fixture
def folds(tmp_path, spectra_csv):
    """Make disjoint, reordered folds with nested training subset indices."""
    dataset = _dataset(spectra_csv, tmp_path / "cache", label_columns="source")
    dataset.set_format(columns=["flux", "width"], dtype=torch.float32)
    train = Subset(Subset(dataset, [5, 0, 7, 2, 3]), [1, 4, 3, 0, 2])
    return train, Subset(dataset, [6, 1, 4])


def _train_one_epoch(output_path, folds, **loader_options):
    """Return one fitted trainer and the observed training and validation batches."""
    train, validation = folds
    batches = {True: [], False: []}
    trainer = _trainer(
        output_path,
        callbacks=[
            {
                "type": f"{__name__}._RecordBatches",
                "args": [batches],
            }
        ],
        train_loader_kwargs={"shuffle": True, **loader_options},
    )
    model = trainer.train(train, validation_data=validation)
    assert model.history[-1, "train_batch_count"] == 3
    assert model.history[-1, "valid_batch_count"] == 2
    assert [len(x) for x, _ in batches[True]] == [2, 2, 1]
    return trainer, batches


def test_standard_loader_is_default_for_torch_formatted_subsets(tmp_path, folds):
    trainer, _ = _train_one_epoch(tmp_path / "default", folds)
    train, _ = folds
    assert trainer.model.get_iterator(train, training=True).dataset is train


def test_arrow_opt_in_preserves_shuffled_fold_training_validation_and_prediction(
    tmp_path, folds
):
    standard, expected = _train_one_epoch(tmp_path / "default", folds)
    arrow, actual = _train_one_epoch(tmp_path / "arrow", folds, prebatch_arrow=True)
    _, validation = folds

    assert arrow.model.get_iterator(validation, training=False).dataset is validation
    _assert_same_batches(actual[True], expected[True])
    _assert_same_batches(actual[False], expected[False])
    np.testing.assert_array_equal(
        arrow.model.predict_proba(validation), standard.model.predict_proba(validation)
    )
    assert arrow.evaluate(validation) == standard.evaluate(validation)
