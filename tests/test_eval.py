"""Public behavior of the classical BPT evaluation helpers."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from GalaxySpectrumClassifier import TabularDataset
from GalaxySpectrumClassifier.eval import BPTClassifier, bpt_features, kewley_2001


def test_bpt_baseline_scores_held_out_rows_in_a_sklearn_pipeline():
    """Clone and evaluate a fixed BPT rule through scikit-learn's public interface."""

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


def test_dataset_predictions_align_with_source_and_mark_abstentions(tmp_path):
    """Keep row order and distinguish invalid flux from an out-of-domain ratio."""

    rows = pd.DataFrame(
        {
            "NII_6584": [1.0, 1.0, 1.0, 100.0],
            "Halpha_6563": [10.0, 0.0, 10.0, 10.0],
            "OIII_5007": [1.0, 10.0, 100.0, 10.0],
            "Hbeta_4861": [10.0, 10.0, 10.0, 10.0],
            "source": [1, 0, 0, 0],
        }
    )
    csv_path = tmp_path / "spectra.csv"
    rows.to_csv(csv_path, index=False)
    dataset = TabularDataset(
        label_columns="source",
        hf_dataset_kwargs={
            "data_files": str(csv_path),
            "cache_dir": str(tmp_path / "hf_cache"),
        },
    )

    np.testing.assert_allclose(
        bpt_features(dataset),
        [[-1.0, -1.0], [np.nan, np.nan], [-1.0, 1.0], [1.0, 0.0]],
    )

    baseline = BPTClassifier(kewley_2001, below=1, above=0)
    predictions = baseline.predict_dataset(dataset)
    classified = predictions.notna()

    assert classified.tolist() == [True, False, True, False]
    assert predictions[classified].tolist() == [1, 0]
    assert (
        balanced_accuracy_score(
            rows.loc[classified, "source"], predictions[classified].tolist()
        )
        == 1.0
    )


def test_classical_bpt_boundaries_reproduce_the_published_curves():
    """Check the demarcation values and the domain of each curved boundary."""
    from GalaxySpectrumClassifier.eval import kauffmann_2003, schawinski_2007

    x = np.array([-1.0, -0.5, 0.05, 0.47, 0.5])
    np.testing.assert_allclose(
        kauffmann_2003(x),
        [0.7190476190, 0.1909090909, np.nan, np.nan, np.nan],
    )
    np.testing.assert_allclose(
        kewley_2001(x),
        [0.7750340136, 0.5611340206, -0.2623809524, np.nan, np.nan],
    )
    np.testing.assert_allclose(
        schawinski_2007(x),
        [-0.6, -0.075, 0.5025, 0.9435, 0.975],
    )
