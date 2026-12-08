Datasets
========

Storage and column order
------------------------

:class:`~GalaxySpectrumClassifier.data.TabularDataset` reads the indexed
Hugging Face ``train`` split. Set ``hf_dataset_kwargs["keep_in_memory"] = False``
for memory-mapped Arrow storage. ``cache_dir`` controls where the cache is
stored. The data backing a Torch-formatted dataset stays in Arrow.

``label_columns`` determines the names and order of targets. The
:attr:`~GalaxySpectrumClassifier.data.TabularDataset.feature_columns` property
reflects the backend's selected column order with the targets excluded.
Use :meth:`~GalaxySpectrumClassifier.data.TabularDataset.set_format` to select
features. For a lazy transform, select inputs with ``transform_kwargs["columns"]``.
The features returned by that transform are resolved at access time, with new
feature columns appended in the order the transform returns them.

Direct indexing keeps the label dimension. Loader batches squeeze a single
label column when ``squeeze_labels=True``, including Arrow-prebatched training.
Set it to ``False`` to keep a single regression target shaped ``(batch_size, 1)``.

.. automodule:: GalaxySpectrumClassifier.data
