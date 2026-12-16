Evaluation
==========

Classical emission-line diagnostics for judging galaxy classifiers against
established references. The module provides:

* the Kauffmann (2003), Kewley (2001) and Schawinski (2007) BPT demarcation
  curves,
* ``bpt_features``, which extracts the [N II] BPT coordinates from a
  ``TabularDataset``,
* ``BPTClassifier``, a scikit-learn compatible baseline that classifies
  galaxies by their position relative to a BPT curve, and
* ``plot_bpt``, which draws the BPT diagram with optional facets, colouring
  and demarcation curves.

.. automodule:: GalaxySpectrumClassifier.eval
