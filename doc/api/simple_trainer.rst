Simple trainer
==============

Pass the training split to ``trainer.train(train_data)`` and the held-out
split to ``trainer.evaluate(test_data)``. The caller builds and chooses both
splits. ``trainer.fit(train_data)`` remains available for existing code.

.. automodule:: GalaxySpectrumClassifier.simple_trainer
