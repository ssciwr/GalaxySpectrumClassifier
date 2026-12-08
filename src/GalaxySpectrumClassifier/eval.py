"""Classical emission-line diagnostics for evaluating galaxy classifiers."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_is_fitted, validate_data


from .data import TabularDataset


def bpt_features(
    dataset: TabularDataset,
    *,
    flux_columns: tuple[str, str, str, str] | None = None,
) -> NDArray[np.float64]:
    """Extract row-aligned [N II] BPT coordinates from stored flux columns.

    Args:
        dataset: Input dataset. Reads stored values after preprocessing and
            before lazy transforms or tensor formatting.
        flux_columns: Names of the [N II] 6584, H-alpha, [O III] 5007 and
            H-beta columns, in that order. Defaults to NII_6584,
            Halpha_6563, OIII_5007 and Hbeta_4861.

    Returns:
        Two columns in input row order, log10([N II] / H-alpha) and
        log10([O III] / H-beta). Rows with missing, nonfinite or
        nonpositive fluxes have NaN in both columns.

    Raises:
        ValueError: If the column names are invalid or the fluxes are nonnumeric.
    """
    if flux_columns is None:
        flux_columns = ("NII_6584", "Halpha_6563", "OIII_5007", "Hbeta_4861")
    if len(flux_columns) != 4:
        raise ValueError("BPT coordinates require four flux column names.")
    columns = list(flux_columns)
    flux_table = dataset.backend.select_columns(list(dict.fromkeys(columns)))
    fluxes = flux_table.with_format("pandas")[:][columns].to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    valid = (np.isfinite(fluxes) & (fluxes > 0)).all(axis=1)
    coordinates = np.full((len(fluxes), 2), np.nan)
    # Subtract logs so finite positive fluxes cannot overflow the ratio.
    log_fluxes = np.log10(fluxes[valid])
    coordinates[valid] = log_fluxes[:, ::2] - log_fluxes[:, 1::2]
    return coordinates


def _hyperbolic_boundary(
    x: ArrayLike, asymptote: float, intercept: float
) -> NDArray[np.float64]:
    """Evaluate the left branch shared by the Kauffmann and Kewley curves."""
    x = np.asarray(x, dtype=np.float64)
    boundary = np.full_like(x, np.nan)
    np.divide(0.61, x - asymptote, out=boundary, where=np.isfinite(x) & (x < asymptote))
    boundary += intercept
    return boundary


def kauffmann_2003(x: ArrayLike) -> NDArray[np.float64]:
    """Evaluate the Kauffmann et al. (2003) empirical star-forming boundary.

    Args:
        x: Log10 of the [N II] 6584 to H-alpha flux ratio.

    Returns:
        Boundary in log10([O III] 5007 / H-beta). The published left
        branch is defined for x < 0.05. Other inputs return NaN.
    """
    return _hyperbolic_boundary(x, asymptote=0.05, intercept=1.30)


def kewley_2001(x: ArrayLike) -> NDArray[np.float64]:
    """Evaluate the Kewley et al. (2001) maximum-starburst curve.

    Args:
        x: Log10 of the [N II] 6584 to H-alpha flux ratio.

    Returns:
        Boundary in log10([O III] 5007 / H-beta). The published left
        branch is defined for x < 0.47. Other inputs return NaN.
    """
    return _hyperbolic_boundary(x, asymptote=0.47, intercept=1.19)


def schawinski_2007(x: ArrayLike) -> NDArray[np.float64]:
    """Evaluate the Schawinski et al. (2007) Seyfert–LINER dividing line.

    Args:
        x: Log10 of the [N II] 6584 to H-alpha flux ratio.

    Returns:
        Boundary in log10([O III] 5007 / H-beta), or NaN for nonfinite
        inputs. Apply this line to spectra in the AGN region to classify
        Seyferts above the line and LINERs below it.
    """
    x = np.asarray(x, dtype=np.float64)
    return np.where(np.isfinite(x), 1.05 * x + 0.45, np.nan)


class BPTClassifier(ClassifierMixin, BaseEstimator):
    """Classify BPT coordinates against a fixed demarcation curve.

    Args:
        boundary: Callable that receives log10([N II] / H-alpha) and returns
            the decision threshold in log10([O III] / H-beta).
        below: Label assigned on or below the curve.
        above: Label assigned above the curve.
        eligible_above: Optional second boundary on the same axes. A row is
            eligible when it lies strictly above this boundary and the
            boundary is finite. Use kewley_2001 to restrict the
            Schawinski divider to the AGN region.
    """

    def __init__(
        self,
        boundary: Callable[[NDArray[np.float64]], ArrayLike],
        *,
        below: str | int,
        above: str | int,
        eligible_above: Callable[[NDArray[np.float64]], ArrayLike] | None = None,
    ) -> None:
        self.boundary = boundary
        self.below = below
        self.above = above
        self.eligible_above = eligible_above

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
                classifier's eligible region.
        """
        check_is_fitted(self, "classes_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        rows, labels = self._classify_coordinates(X)
        if len(rows) != len(X):
            raise ValueError(
                "BPT coordinates fall outside the classifier's eligible region."
            )
        return labels

    def predict_dataset(
        self,
        dataset: TabularDataset,
        *,
        flux_columns: tuple[str, str, str, str] | None = None,
    ) -> pd.Series:
        """Classify a dataset while retaining rows where the rule abstains.

        Args:
            dataset: Input dataset containing the four emission-line fluxes.
            flux_columns: Optional names of the four columns in the order
                accepted by bpt_features.

        Returns:
            A Series in dataset row order. Invalid fluxes and coordinates
            outside the classifier's eligible region have missing predictions.

        This method applies the fixed boundary directly and can be called
        before fitting the scikit-learn interface.
        """
        coordinates = bpt_features(dataset, flux_columns=flux_columns)
        rows, labels = self._classify_coordinates(coordinates)
        predictions = pd.Series(
            pd.NA, index=pd.RangeIndex(len(coordinates)), dtype=object
        )
        predictions.iloc[rows] = labels
        return predictions.convert_dtypes()

    def _classify_coordinates(
        self, coordinates: NDArray[np.float64]
    ) -> tuple[NDArray[np.intp], NDArray]:
        """Return the input positions and class labels for eligible coordinates."""
        rows = np.flatnonzero(np.isfinite(coordinates).all(axis=1))
        if rows.size == 0:
            return rows, np.asarray([self.below, self.above])[:0]

        x, y = coordinates[rows].T
        threshold = np.broadcast_to(
            np.asarray(self.boundary(x), dtype=np.float64), x.shape
        )
        eligible = np.isfinite(threshold)
        if self.eligible_above is not None:
            lower_bound = np.broadcast_to(
                np.asarray(self.eligible_above(x), dtype=np.float64), x.shape
            )
            eligible &= np.isfinite(lower_bound) & (y > lower_bound)
        labels = np.where(y[eligible] <= threshold[eligible], self.below, self.above)
        return rows[eligible], labels
