"""Scikit-learn integration for the classical BPT classifier."""

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline


def test_bpt_baseline_scores_held_out_rows_in_a_sklearn_pipeline():
    """Clone and evaluate a fixed BPT rule through scikit-learn's public interface."""
    from GalaxySpectrumClassifier.eval import BPTClassifier, kewley_2001

    # These x values are on the published left branch. At each x, y = -1
    # falls below the Kewley boundary and y = 1 falls above it.
    X = np.array(
        [
            [-1.0, -1.0],
            [-1.0, 1.0],
            [-0.8, -1.0],
            [-0.8, 1.0],
            [-0.6, -1.0],
            [-0.6, 1.0],
            [-0.4, -1.0],
            [-0.4, 1.0],
        ]
    )
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    baseline = BPTClassifier(kewley_2001, below=1, above=0)
    pipeline = Pipeline([("bpt", clone(baseline))])

    results = cross_validate(
        pipeline,
        X,
        y,
        cv=2,
        scoring="balanced_accuracy",
        return_estimator=True,
        error_score="raise",
    )

    np.testing.assert_array_equal(results["test_score"], [1.0, 1.0])
    np.testing.assert_array_equal(results["estimator"][0].classes_, [0, 1])
    np.testing.assert_array_equal(results["estimator"][0].predict(X), y)
