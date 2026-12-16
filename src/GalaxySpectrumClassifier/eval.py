"""Classical emission-line diagnostics for evaluating galaxy classifiers."""

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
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
    np.divide(
        0.61,
        x - asymptote,
        out=boundary,
        where=np.isfinite(x) & (x < asymptote),
    )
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


def _bpt_categories(
    metadata: pd.DataFrame, column: str | None
) -> tuple[NDArray[np.intp], list[str | None]]:
    """Encode categories in display order, retaining missing values as a group."""
    if column is None:
        return np.zeros(len(metadata), dtype=np.intp), [None]
    codes, values = pd.factorize(metadata[column], sort=True, use_na_sentinel=False)
    return codes, [str(value) if pd.notna(value) else "Missing" for value in values]


def _bpt_limits(coordinate: NDArray[np.float64]) -> tuple[float, float]:
    """Pad the observed limits, keeping a visible range for constant coordinates."""
    low, high = float(coordinate.min()), float(coordinate.max())
    padding = max((high - low) * 0.05, 0.05)
    return low - padding, high + padding


def plot_bpt(
    dataset: TabularDataset,
    *,
    split_by: str | None = None,
    models: Mapping[str, Callable[[NDArray[np.float64]], ArrayLike]] | None = None,
    flux_columns: tuple[str, str, str, str] | None = None,
    color_by: str | None = None,
    label_column: str | None = None,
    figsize: tuple[float, float] = (8.5, 5.5),
) -> Figure:
    """Plot [N II] BPT coordinates with optional facets and diagnostic curves.

    Args:
        dataset: Input dataset. Fluxes and grouping columns are read from
            stored values after preprocessing and before lazy transforms.
        split_by: Optional column whose distinct values define panels.
            Panels share axis limits.
        models: Mapping from legend labels to boundary functions evaluated
            on the x-axis. Defaults to the Kauffmann and Kewley curves.
            Pass an empty mapping to omit boundaries.
        flux_columns: Optional names of the four columns in the order
            accepted by bpt_features.
        color_by: Optional column for categorical point colors and a
            colorbar. With facets, defaults to using the panel colors
            without a colorbar.
        label_column: Optional column whose values determine point
            markers. Defaults to the dataset's sole label column if set.
        figsize: tuple of floats giving the figure size in inches. Optional. Defaults to (8.5, 5.5)
    Returns:
        A Matplotlib figure. Rows with invalid fluxes are omitted.

    Raises:
        ValueError: If there are no valid flux ratios, a requested column
            is absent, or flux values cannot be read as numbers.
    """
    coordinates = bpt_features(dataset, flux_columns=flux_columns)
    valid = np.isfinite(coordinates).all(axis=1)
    if not valid.any():
        raise ValueError("No rows have valid fluxes for the BPT diagram.")

    if label_column is None and len(dataset.label_columns) == 1:
        label_column = dataset.label_columns[0]

    color_column = color_by if color_by is not None else split_by
    columns = list(
        dict.fromkeys(
            column
            for column in (split_by, color_column, label_column)
            if column is not None
        )
    )
    metadata = (
        dataset.backend.select_columns(columns).with_format("pandas")[:]
        if columns
        else pd.DataFrame(index=pd.RangeIndex(len(coordinates)))
    )

    points = pd.DataFrame(coordinates, columns=["x", "y"])
    points["panel"], panels = _bpt_categories(metadata, split_by)
    points["source"], labels = _bpt_categories(metadata, label_column)
    color_scale = None
    if color_column is not None:
        if color_column == split_by:
            points["color"], colors = points["panel"], panels
        else:
            points["color"], colors = _bpt_categories(metadata, color_column)
        cmap = colormaps["viridis"].resampled(len(colors))
        norm = BoundaryNorm(np.arange(len(colors) + 1) - 0.5, cmap.N)
        color_scale = ScalarMappable(norm=norm, cmap=cmap)
    points = points.loc[valid]

    x, y = coordinates[valid].T
    xlim, ylim = _bpt_limits(x), _bpt_limits(y)
    if models is None:
        models = {
            "Kauffmann et al. (2003)": kauffmann_2003,
            "Kewley et al. (2001)": kewley_2001,
        }
    curve_x = np.linspace(*xlim, 2048)
    curves = [
        (
            name,
            np.broadcast_to(np.asarray(model(curve_x), dtype=float), curve_x.shape),
        )
        for name, model in models.items()
    ]

    ncols = min(len(panels), 3)
    nrows = (len(panels) + ncols - 1) // ncols
    figure = Figure(
        figsize=figsize if split_by is None else (4 * ncols, 3 * nrows),
        layout="constrained",
    )
    axes = figure.subplots(
        nrows, ncols, sharex=True, sharey=True, squeeze=False
    ).ravel()
    panel_axes = axes[: len(panels)]

    markers = ("o", "+", "^", "s", "x", "D", "v", "P", "*", "<", ">", "p", "h")
    class_markers = [markers[index % len(markers)] for index in range(len(labels))]
    class_colors = [f"C{index % 10}" for index in range(len(labels))]
    for (panel_index, source_index), rows in points.groupby(["panel", "source"]):
        marker = class_markers[source_index]
        color = (
            class_colors[source_index]
            if color_scale is None
            else color_scale.to_rgba(rows["color"])
        )
        panel_axes[panel_index].scatter(
            rows["x"],
            rows["y"],
            color=color,
            marker=marker,
            s=8 if marker in ("+", "x") else 3,
            linewidths=0.4,
            alpha=0.45,
            rasterized=True,
            label=labels[source_index],
        )

    line_styles = ("--", "-", ":", "-.")
    for axis, title in zip(panel_axes, panels, strict=True):
        if title is not None:
            axis.set_title(title)
        for index, (name, curve_y) in enumerate(curves):
            axis.plot(
                curve_x,
                curve_y,
                color="black",
                linewidth=1.2,
                linestyle=line_styles[index % len(line_styles)],
                label=name,
            )

    for axis in axes[len(panels) :]:
        axis.set_axis_off()
    # The lowest populated panel in a column can be above the last grid row.
    for axis in panel_axes[-ncols:]:
        axis.tick_params(labelbottom=True)

    panel_axes[0].set(xlim=xlim, ylim=ylim)
    figure.supxlabel(r"$\log_{10}([\mathrm{N\,II}]\,\lambda 6584 / \mathrm{H}\alpha)$")
    figure.supylabel(r"$\log_{10}([\mathrm{O\,III}]\,\lambda 5007 / \mathrm{H}\beta)$")

    class_handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=class_markers[index],
            markersize=6,
            color=class_colors[index] if color_scale is None else "0.25",
            label=labels[index],
        )
        for index in sorted(points["source"].unique())
        if labels[index] is not None
    ]
    handles = [*class_handles, *panel_axes[0].lines]
    if handles:
        figure.legend(
            handles=handles,
            loc="outside upper center",
            ncols=min(4, len(handles)),
        )

    if color_by is not None:
        colorbar = figure.colorbar(
            color_scale,
            ax=list(panel_axes),
            ticks=np.arange(len(colors)),
            label=color_by.replace("_", " ").capitalize(),
        )
        colorbar.set_ticklabels(colors)
    return figure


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
