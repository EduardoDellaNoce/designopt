"""Keep estimator fitting options aligned with their observations.

Subset or append row metadata with the corresponding training rows.
Separate static options from row data and route weights to the selected estimator fit keyword.

Metadata is additional observation data or fitting controls, such as weights and
row-specific offsets.
A scikit-learn pipeline applies several processing steps before its final estimator.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.surrogate.model_protocols import _real_numeric_array


@dataclass(frozen=True, slots=True, eq=False)
class FitMetadataPolicy(ImmutableArrayRecord):
    """Separate static fit options from observation-associated metadata.

    Parameters
    ----------
    static_options : mapping, optional
        Keyword values independent of observations, such as routing controls.
    row_metadata : mapping, optional
        Arrays with one leading-axis entry per supplied observation. Filtering,
        cross-validation, and appending preserve this association.
    sample_weight_parameter : str, optional
        Explicit estimator fit keyword for observation weights. Omission routes
        to the final pipeline step when present, otherwise ``sample_weight``.

    Raises
    ------
    ValueError
        If a key appears in both mappings, or ``sample_weight_parameter`` is not a
        nonempty string.

    Notes
    -----
    Pipeline routing is explicit keyword routing and does not change sklearn's
    global metadata-routing configuration. Unsupported requested metadata is
    reported by the estimator instead of silently discarded.

    Metadata is additional observation data or fitting controls. A mapping stores names
    as keys and data as values.
    A pipeline applies several processing steps before its final estimator. Keyword
    routing sends named arguments to that estimator.
    Fields cannot be reassigned, and supported nested containers receive read-only
    copies. These retained values are immutable through ordinary access. Unsupported
    objects remain shared and can still be mutable, meaning their state can change.
    """

    static_options: Mapping[str, object] = field(default_factory=dict)
    row_metadata: Mapping[str, object] = field(default_factory=dict)
    sample_weight_parameter: str | None = None

    def __post_init__(self) -> None:
        if set(self.static_options) & set(self.row_metadata):
            raise ValueError("fit_metadata keys must identify either static or row options")
        if self.sample_weight_parameter is not None and (
            not isinstance(self.sample_weight_parameter, str) or not self.sample_weight_parameter
        ):
            raise ValueError("sample_weight_parameter must be a nonempty string")
        ImmutableArrayRecord.__post_init__(self)

    def subset(self, indices: np.ndarray, total_rows: int) -> FitMetadataPolicy:
        """Select row metadata while retaining static fitting controls.

        Parameters
        ----------
        indices : ndarray
            Integer indices or Boolean mask in the source observation order.
        total_rows : int
            Number of source observations before filtering.

        Returns
        -------
        FitMetadataPolicy
            Metadata aligned with selected rows, with read-only copies of supported containers.

        Raises
        ------
        ValueError
            If a row-metadata value does not match the source row count.

        Notes
        -----
        A Boolean mask selects rows where its value is True. Integer indices identify
        rows, beginning at zero.
        Supported containers are copied to prevent ordinary writes to retained metadata.
        Values with unsupported types remain shared with the caller.
        """
        selected: dict[str, object] = {}
        for key, value in self.row_metadata.items():
            array = np.asarray(value)
            if array.ndim == 0 or array.shape[0] != total_rows:
                raise ValueError(f"fit_metadata row option {key} must match observation rows")
            selected[key] = array[indices]
        return FitMetadataPolicy(self.static_options, selected, self.sample_weight_parameter)

    def appended(self, other: FitMetadataPolicy) -> FitMetadataPolicy:
        """Append compatible row metadata for retained and new observations.

        Parameters
        ----------
        other : FitMetadataPolicy
            Metadata for the new observations, with matching row-associated keys.

        Returns
        -------
        FitMetadataPolicy
            Concatenated row metadata and the selected static controls.

        Raises
        ------
        ValueError
            If either batch omits metadata retained by its counterpart.
        """
        if set(self.row_metadata) != set(other.row_metadata):
            raise ValueError("fit_metadata append must preserve row-associated keys")
        if FitMetadataPolicy(
            self.static_options, sample_weight_parameter=self.sample_weight_parameter
        ) != FitMetadataPolicy(
            other.static_options, sample_weight_parameter=other.sample_weight_parameter
        ):
            raise ValueError("fit_metadata append must preserve static controls")
        return FitMetadataPolicy(
            self.static_options,
            {
                key: np.concatenate((np.asarray(value), np.asarray(other.row_metadata[key])))
                for key, value in self.row_metadata.items()
            },
            self.sample_weight_parameter,
        )

    def keywords(self, estimator: object, sample_weight: FloatArray | None) -> dict[str, object]:
        """Build estimator keywords with deliberate pipeline weight routing.

        Parameters
        ----------
        estimator : object
            Estimator or search wrapper about to be fitted.
        sample_weight : ndarray or None
            Validated weight vector aligned with its observations.

        Returns
        -------
        dict
            Static options, row metadata, and requested observation weights.

        Raises
        ------
        ValueError
            If the weight keyword already names a static option or row metadata.

        Notes
        -----
        A pipeline applies several processing steps before its final estimator.
        Routing names the final step in the weight keyword so that step receives the
        observation weights.
        """
        result = dict(self.static_options) | dict(self.row_metadata)
        if sample_weight is not None:
            name = self.sample_weight_parameter
            if name is None:
                candidate = getattr(estimator, "estimator", estimator)
                steps = getattr(candidate, "steps", None)
                name = f"{steps[-1][0]}__sample_weight" if steps else "sample_weight"
            if name in result:
                raise ValueError("sample_weight duplicates fit_metadata")
            result[name] = sample_weight
        return result


def observation_weights(value: object | None, rows: int) -> FloatArray | None:
    """Validate nonnegative finite weights associated with observation rows.

    Parameters
    ----------
    value : array_like or None
        Weight vector; None means unweighted fitting.
    rows : int
        Expected observation count before filtering.

    Returns
    -------
    ndarray or None
        Validated row weights.

    Raises
    ------
    ValueError
        If weights are not aligned, finite, nonnegative, or all zero.

    Notes
    -----
    Weights stay associated with source rows before filtering. Nonnegative finite
    weights with positive total weight define a valid weighted fit.
    """
    if value is None:
        return None
    weights = _real_numeric_array(value, "sample_weight")
    if (
        weights.shape != (rows,)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0)
        or not np.any(weights > 0)
    ):
        raise ValueError("sample_weight must be an aligned nonnegative finite nonzero vector")
    return weights
