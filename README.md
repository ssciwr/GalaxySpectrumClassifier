# Welcome to GalaxySpectrumClassifier

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GitHub Workflow Status](https://img.shields.io/github/actions/workflow/status/ssciwr/GalaxySpectrumClassifier/ci.yml?branch=main)](https://github.com/ssciwr/GalaxySpectrumClassifier/actions/workflows/ci.yml)
[![Documentation Status](https://readthedocs.org/projects/GalaxySpectrumClassifier/badge/)](https://GalaxySpectrumClassifier.readthedocs.io/)
[![codecov](https://codecov.io/gh/ssciwr/GalaxySpectrumClassifier/branch/main/graph/badge.svg)](https://codecov.io/gh/ssciwr/GalaxySpectrumClassifier)

## Installation

`GalaxySpectrumClassifier` requires Python 3.13 or newer. The package pulls in
the scientific Python stack used by the trainers, including `pandas`,
`scikit-learn`, `torch`, `skorch`, and `torchvision`, as well as hugginface's `datasets` library.

To install directly from a checkout of this repository:

```sh
git clone git@github.com:ssciwr/GalaxySpectrumClassifier.git
cd GalaxySpectrumClassifier
python -m pip install .
```

PyPi releases will be available in the future.

## Development installation

For development of `GalaxySpectrumClassifier`, use an editable installation from this repository:

```sh
git clone git@github.com:ssciwr/GalaxySpectrumClassifier.git
cd GalaxySpectrumClassifier
python -m pip install --editable .[tests]
```

Having done so, the test suite can be run using `pytest`:

```sh
python -m pytest
```

## Building the documentation

The Sphinx documentation can also be built locally from a repository checkout.
Install the package in editable mode with its documentation dependencies:

```sh
python -m pip install --editable ".[docs]"
```

Then run the platform-independent Sphinx build command from the repository
root:

```sh
python -m sphinx -M html doc doc/build
```

The generated documentation starts at `doc/build/html/index.html`; open that
file in a web browser. On systems with `make`, the equivalent command is:

```sh
make -C doc html
```

On Windows, the bundled command file can be used instead:

```bat
doc\make.bat html
```

The example notebooks are rendered as part of the documentation but are not
executed during the build. To require a warning-free build when reviewing
documentation changes, add `-W`:

```sh
python -m sphinx -M html doc doc/build -W
```

## Usage overview

`GalaxySpectrumClassifier` provides a small set of configurable building blocks
for training galaxy-spectrum classifiers and related tabular models:

- `TabularDataset` presents a directory of tabular files as one indexed dataset.
- `SimpleTrainer` fits models after converting a dataset to full `X, y` arrays.
- `EpochTrainer` trains torch modules over repeated epochs through `skorch`.
- `load_skops`, `load_default`, and `load_torch` restore exported estimators
  for prediction.

Most objects can be created directly from dictionaries, which makes YAML files a
convenient way to describe an experiment. The `configs/` directory contains
examples for sklearn and skorch-based training. Both trainers accept dataset
splits at call time. Run this example from the repository root after preparing
the Arrow cache shown in the [dataset notebook](notebooks/dataset_examples.ipynb).

```python
from pathlib import Path

import torch
import yaml
from torch.utils.data import random_split

from GalaxySpectrumClassifier import SimpleTrainer, TabularDataset

with open("configs/binary_classsifier_simple_example.yaml") as stream:
    config = yaml.safe_load(stream)

loader_options = config["dataset"]["hf_dataset_kwargs"]
loader_options["data_files"] = str(Path("notebooks") / loader_options["data_files"])
dataset = TabularDataset.from_config(config["dataset"])
train_data, test_data = random_split(
    dataset, [0.8, 0.2], generator=torch.Generator().manual_seed(42)
)
trainer = SimpleTrainer.from_config(
    config["trainer"] | {"output_path": "training/example"}
)

trainer.train(train_data)
scores = trainer.evaluate(test_data)
trainer.save_snapshot("example-run")
```

### Output directories and snapshots

Trainer output paths are deterministic. With `name` omitted, a trainer writes
to exactly the configured `output_path`; with `name="experiment-2"`, it writes
to `output_path/experiment-2`. No date or time is added. A newly constructed
trainer requires that final directory not exist, which prevents an
experiment from accidentally overwriting another one.

Loading a snapshot reuses its saved output path by default. Pass `save_to` to
write subsequent artifacts beneath a new base output directory instead (the
saved `name` is still appended, if present). The new final directory must not
already exist:

```python
restored = SimpleTrainer.load_snapshot(
    "training/example/example-run",
    save_to="training/resumed",
)
```

### Config-driven trainers

Trainer configuration uses dotted import paths for models, metrics, callbacks,
calibrators, optimizers, losses, and other pluggable pieces. For example,
`model_type: sklearn.ensemble.RandomForestClassifier` builds an sklearn random
forest, while `model_type: skorch.NeuralNetClassifier` builds a skorch-wrapped
torch network. Nested values of the form `{"type": "package.Object"}` are
resolved to live Python objects, which is useful for torch modules and losses in
YAML.

`SimpleTrainer` is intended for estimators that can train on materialized
feature and target arrays. It supports sklearn-style estimators, skorch
estimators, optional sklearn calibration wrappers, task-aware metrics, snapshots,
and standalone model export.

`EpochTrainer` trains torch models in batches over multiple epochs with
skorch callbacks and checkpointing. Pass a validation split to
`trainer.train(train_data, validation_data=val_data)`, then score held-out
samples with `trainer.evaluate(test_data)`. Caller-supplied datasets are
provided again after loading a snapshot. Older configs and snapshots with
`*_dataset_args` and `*_dataset_kwargs` still supply default splits.

When building splits for `EpochTrainer`, use the target shape and dtype expected
by the loss. For example, binary classification with `BCEWithLogitsLoss` uses
floating-point labels with one scalar per sample. For an MSE regression model
with output shaped `(batch_size, 1)`, use `squeeze_labels=False` to keep the target
column dimension. See the [epoch trainer notebook](notebooks/epochtrainer_examples.ipynb).

#### Arrow batches for epoch training

Enable direct Arrow gathering in the trainer configuration and call
`set_format()` on the underlying `TabularDataset` to select Torch formatting.

```yaml
trainer:
  train_loader_kwargs:
    prebatch_arrow: true
```

For eligible `TabularDataset` inputs, including PyTorch `Subset` splits, the
trainer gathers the selected rows and columns as one `(X, y)` pair per batch.
The existing batch sampler controls batch size, shuffle order, and `drop_last`.
The standard loader is the default and handles validation, prediction, and
ineligible training inputs such as lazy transforms and Hugging Face indexed
views.

### Tabular datasets

`TabularDataset` treats each row in a directory of tabular files as one sample.
It loads the sorted files matching `*.{data_format}` with Hugging Face
`datasets.load_dataset`. The format can be any loading script supported by Hugging
Face Datasets, such as `csv` or `parquet`, and rows can be indexed like a torch
dataset. If `hf_dataset_kwargs` contains `data_files`, that value is passed through
unchanged and `path` must be omitted; exactly one of `path` and `data_files` is
required. Choose training, validation, and test splits from the dataset in the
calling workflow.

The dataset configuration names the data path, Hugging Face format, loader options,
and target column or columns:

```python
from GalaxySpectrumClassifier import TabularDataset

dataset = TabularDataset(
    path="data/classification_v2",
    data_format="csv",
    hf_dataset_kwargs={"delimiter": ","},
    label_columns="source",
)

features, target = dataset[0]
```

`label_columns` names the targets in the order they appear in `y`.
`feature_columns` is a read-only property derived from Hugging Face's selected
column order, excluding the targets. Use `dataset.set_format(columns=[...])` to
choose and order features. It includes the labels automatically.
`dataset.reset_format()` restores all feature columns and Torch formatting.

`hf_dataset_kwargs` is forwarded to `datasets.load_dataset`. Set `cache_dir` to
choose the Arrow cache location and `keep_in_memory=False` to use memory mapping
for out-of-core access. `keep_in_memory=True` loads the backing table into RAM.
Training uses indexed datasets with `streaming=False`.

Hugging Face applies `pre_filter` and `pre_transform` through `filter` and `map`
and manages their caches. A lazy `transform` runs when rows are retrieved.
Use `transform_kwargs["columns"]` to select its inputs. For a dataset with a
lazy transform, `feature_columns` describes those inputs. The returned keys
determine which features go into the actual batch. Hooks may be callables or
dotted import paths, and their respective `*_kwargs` dictionaries are forwarded
to the Hugging Face operation.

### Torch, sklearn, and skorch

The trainers are designed to bridge sklearn-style and torch-style workflows.
Use sklearn estimators directly with `SimpleTrainer` when the model consumes
full arrays. Use skorch estimators with `SimpleTrainer` when a torch module can
still be trained through the sklearn estimator interface.

For longer neural-network training runs, use `EpochTrainer`. It builds the
appropriate skorch wrapper for the configured task:

- `NeuralNetBinaryClassifier` for binary classification.
- `NeuralNetClassifier` for multiclass classification.
- `NeuralNetRegressor` for regression.

This keeps torch modules usable in sklearn-like workflows while still allowing
batch loading, callbacks, checkpointing, and metrics during epoch-based
training.

## Inference

Load a trusted trainer export directly and use the returned estimator's native
API. `SimpleTrainer` writes a self-contained skops file:

```python
import numpy as np

from GalaxySpectrumClassifier import load_skops

model = load_skops("training/run/model.skops")
predictions = model.predict(np.load("features.npy"))
probabilities = model.predict_proba(np.load("features.npy"))
```

`EpochTrainer` writes a directory containing `model.yaml` and either
`params.pt` (`default`) or `model.pt` (`pt`):

```python
from GalaxySpectrumClassifier import load_default, load_torch

model = load_default("training/run/default-export", device="cpu")
pt_model = load_torch("training/run/pt-export", device="cpu")
```

For a multiclass epoch export, pass the encoded class count, for example
`load_default(path, nclasses=3)`. Classification labels are integer indices
starting at zero. The returned sklearn or skorch estimator defines the accepted
input type and exposes its own `predict` and, where supported,
`predict_proba`. Loading trusts the artifact, so only load exports you produced
or otherwise trust.

## Acknowledgments

This repository was set up using the [SSC Cookiecutter for Python Packages](https://github.com/ssciwr/cookiecutter-python-package).
