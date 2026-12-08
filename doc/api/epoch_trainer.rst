Epoch trainer
=============

Pass the training, validation, and test datasets at call time. In the example
YAML files, the ``datasets`` section describes the splits and the ``trainer``
section configures the model. Given the parsed configuration, build and use
the splits like this.

.. code-block:: python

   from GalaxySpectrumClassifier import EpochTrainer, TabularDataset

   splits = {
       name: TabularDataset.from_config(settings)
       for name, settings in config["datasets"].items()
   }
   trainer = EpochTrainer.from_config(config["trainer"])
   trainer.train(splits["train"], validation_data=splits["val"])
   scores = trainer.evaluate(splits["test"])

Supply the datasets again when training or evaluating after loading a snapshot.
Older configurations and snapshots can still supply default splits through their
``*_dataset_args`` and ``*_dataset_kwargs`` settings. Explicit datasets take
precedence for the current call.

Arrow training batches
----------------------

Call ``set_format()`` on the underlying
:class:`~GalaxySpectrumClassifier.data.TabularDataset` to select Torch formatting,
then enable prebatching in the trainer configuration.

.. code-block:: yaml

   trainer:
     train_loader_kwargs:
       prebatch_arrow: true

For an eligible Torch-formatted dataset, the loader gathers the sampled rows
from Arrow and passes one ``(X, y)`` tensor pair per batch to skorch. It reuses
the existing batch sampler, including its shuffle and ``drop_last`` settings.
Eligible datasets use scalar numeric or boolean columns without nulls. Lazy
transforms, Hugging Face indexed views, and custom collation use the standard
training loader. Validation and prediction use the standard loader.

Arrow prebatching works with either memory-mapped or in-memory Arrow tables.
Set ``hf_dataset_kwargs["keep_in_memory"] = False`` for out-of-core access.

.. automodule:: GalaxySpectrumClassifier.epoch_trainer
