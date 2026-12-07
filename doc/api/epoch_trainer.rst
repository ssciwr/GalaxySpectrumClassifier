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

.. automodule:: GalaxySpectrumClassifier.epoch_trainer
