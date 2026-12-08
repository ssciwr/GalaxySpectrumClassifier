"""Classical emission-line diagnostics for evaluating galaxy classifiers."""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_is_fitted, validate_data


def kewley_2001(x: ArrayLike) -> NDArray[np.float64]:
    """Evaluate the Kewley et al. (2001) maximum-starburst curve.

    Args:
        x: Log10 of the [N II] 6584 to H-alpha flux ratio.

    Returns:
        Boundary in log10([O III] 5007 / H-beta). The published left
        branch is defined for x < 0.47. Other inputs return NaN.
    """
    x = np.asarray(x, dtype=np.float64)
    boundary = np.full_like(x, np.nan)
    np.divide(0.61, x - 0.47, out=boundary, where=np.isfinite(x) & (x < 0.47))
    boundary += 1.19
    return boundary


class BPTClassifier(ClassifierMixin, BaseEstimator):
    """Classify BPT coordinates against a fixed demarcation curve.

    Args:
        boundary: Callable that receives log10([N II] / H-alpha) and returns
            the decision threshold in log10([O III] / H-beta).
        below: Label assigned on or below the curve.
        above: Label assigned above the curve.
    """

    def __init__(
        self,
        boundary: Callable[[NDArray[np.float64]], ArrayLike],
        *,
        below: str | int,
        above: str | int,
    ) -> None:
        self.boundary = boundary
        self.below = below
        self.above = above

    def fit(self, X: ArrayLike, y: ArrayLike) -> "BPTClassifier":
        """Validate the coordinate and label schema for scikit-learn callers.

        Args:
            X: Two columns in order: log10([N II] / H-alpha) and
                log10([O III] / H-beta).
            y: Target labels corresponding to the rows of X.

        Returns:
            This estimator. Fitting leaves the supplied boundary fixed.

        Raises:
            ValueError: If the coordinate shape or class labels are invalid.
        """
        X, y = validate_data(self, X, y, dtype=np.float64, ensure_min_features=2)
        if X.shape[1] != 2:
            raise ValueError(
                "BPT classification requires exactly two log-ratio columns."
            )
        classes = unique_labels([self.below, self.above])
        if len(classes) != 2:
            raise ValueError("The below-curve and above-curve labels must differ.")
        if not np.all(np.isin(unique_labels(y), classes)):
            raise ValueError(
                "Target labels must match the configured BPT class labels."
            )
        self.classes_ = classes
        return self

    def predict(self, X: ArrayLike) -> NDArray:
        """Assign a class label to each eligible row in X.

        Args:
            X: Two columns in the same order used for fitting.

        Returns:
            Class labels in input row order.

        Raises:
            ValueError: If any coordinate is invalid or outside the
                selected boundary's domain.
        """
        check_is_fitted(self, "classes_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        threshold = np.broadcast_to(
            np.asarray(self.boundary(X[:, 0]), dtype=np.float64), (len(X),)
        )
        if not np.isfinite(threshold).all():
            raise ValueError("BPT coordinates fall outside the boundary's domain.")
        return np.where(X[:, 1] <= threshold, self.below, self.above)
