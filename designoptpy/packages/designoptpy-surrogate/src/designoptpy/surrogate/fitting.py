# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Fit options that stay aligned with their observations, and weighted standardization.

Fit metadata is the keyword data that an estimator fit receives besides the designs and
responses, such as observation weights and row-specific offsets. :class:`FitMetadataPolicy`
keeps two kinds apart. Static options do not depend on the rows. Row metadata has one entry
per observation. Row filtering, cross-validation folds, and appended batches select or join
the row metadata together with their rows. The separation keeps row filtering from changing
the static options.

A scikit-learn pipeline applies several processing steps before its final estimator. Its fit
receives step options as keywords of the form ``<step>__<name>``. The policy routes the
observation weights to the final step explicitly. It does not change the global
metadata-routing configuration of scikit-learn. The estimator reports metadata that it does
not accept, so no metadata is discarded silently.

Weighted standardization. The kernel learners subtract the weighted mean ``mu = sum(w * x)``
from each design column and divide it by its weighted standard deviation. The kernel geometry
then does not depend on the units of each design variable. The weights ``w`` sum to one. The
variance uses the unbiased denominator of reliability weights,
``sum(w * (x - mu)**2) / (1 - sum(w**2))``.
Equal weights give the ordinary sample variance with denominator ``n - 1``. One effective
observation (``sum(w**2) == 1``) has no spread. A column without spread keeps the scale 1, so
it is only centered.

An exactly constant column (every row holds the same value) gets that value as its center
before any weighted sum. The weighted sum of a constant can differ from it by rounding, for
example ``6.999999999999999`` for the value 7 with class-prior weights. The residuals would
then give a scale near ``1e-15``, and an ordinary query change would grow by about ``1e15``.
The exact test applies the zero-spread rule to such columns in every fold and in the final fit.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.surrogate.model_protocols import _real_numeric_array


@dataclass(frozen=True, slots=True, eq=False)
class FitMetadataPolicy(ImmutableArrayRecord):
    """Static fit options and row metadata of an estimator fit.

    The record stores snapshots of its fields (see
    :class:`~designoptpy.core.arrays.ImmutableArrayRecord`). Objects that a snapshot does not
    copy, such as functions, stay shared with the caller.

    Parameters
    ----------
    static_options : mapping, default={}
        Fit keywords that do not depend on the observations.
    row_metadata : mapping, default={}
        Fit keywords whose values have one leading-axis entry per observation.
    sample_weight_parameter : str or None, default=None
        Fit keyword that receives the observation weights. None selects
        ``<final step>__sample_weight`` for a pipeline, also inside a search wrapper or a
        target transformer, and ``sample_weight`` otherwise.

    Raises
    ------
    ValueError
        If a key appears in both mappings, or ``sample_weight_parameter`` is not a nonempty
        string.
    """

    static_options: Mapping[str, object] = field(default_factory=dict)
    row_metadata: Mapping[str, object] = field(default_factory=dict)
    sample_weight_parameter: str | None = None

    def __post_init__(self) -> None:
        """Check that the two option groups are disjoint, then store snapshots."""
        if set(self.static_options) & set(self.row_metadata):
            raise ValueError("fit_metadata keys must identify either static or row options")
        if self.sample_weight_parameter is not None and (
            not isinstance(self.sample_weight_parameter, str) or not self.sample_weight_parameter
        ):
            raise ValueError("sample_weight_parameter must be a nonempty string")
        ImmutableArrayRecord.__post_init__(self)

    def subset(self, indices: np.ndarray, total_rows: int) -> FitMetadataPolicy:
        """Return a policy whose row metadata holds only the selected rows.

        Parameters
        ----------
        indices : ndarray
            Zero-based integer indices or a Boolean mask, in the source row order.
        total_rows : int
            Number of source rows.

        Returns
        -------
        FitMetadataPolicy
            New policy with the selected row metadata and the same static options.

        Raises
        ------
        ValueError
            If a row-metadata value is a scalar or its leading axis is not ``total_rows``.
        """
        selected: dict[str, object] = {}
        for key, value in self.row_metadata.items():
            array = np.asarray(value)
            if array.ndim == 0 or array.shape[0] != total_rows:
                raise ValueError(f"fit_metadata row option {key} must match observation rows")
            selected[key] = array[indices]
        return FitMetadataPolicy(self.static_options, selected, self.sample_weight_parameter)

    def appended(self, other: FitMetadataPolicy) -> FitMetadataPolicy:
        """Return a policy whose row metadata holds these rows followed by the rows of ``other``.

        Parameters
        ----------
        other : FitMetadataPolicy
            Metadata of the new rows, with the same row-metadata keys, static options, and
            ``sample_weight_parameter``.

        Returns
        -------
        FitMetadataPolicy
            New policy with the row metadata joined along the leading axis.

        Raises
        ------
        ValueError
            If the row-metadata keys, the static options, or ``sample_weight_parameter``
            differ.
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
        """Return the fit keywords of one estimator: static options, row metadata, and weights.

        Parameters
        ----------
        estimator : object
            Estimator, pipeline, search wrapper, or target transformer about to be fitted. It
            selects the default weight keyword (see ``sample_weight_parameter``).
        sample_weight : ndarray or None
            Validated weights aligned with the rows. None adds no weight keyword.

        Returns
        -------
        dict
            New mapping from keyword name to value.

        Raises
        ------
        ValueError
            If the weight keyword already names a static option or row metadata.
        """
        result = dict(self.static_options) | dict(self.row_metadata)
        if sample_weight is not None:
            name = self.sample_weight_parameter
            if name is None:
                candidate = getattr(estimator, "estimator", estimator)
                candidate = getattr(candidate, "regressor", candidate)
                steps = getattr(candidate, "steps", None)
                name = f"{steps[-1][0]}__sample_weight" if steps else "sample_weight"
            if name in result:
                raise ValueError("sample_weight duplicates fit_metadata")
            result[name] = sample_weight
        return result


def observation_weights(value: ArrayLike | None, rows: int) -> FloatArray | None:
    """Return validated observation weights.

    Parameters
    ----------
    value : array_like or None
        Weight of each row, before any row filtering. None means an unweighted fit.
    rows : int
        Number of rows.

    Returns
    -------
    ndarray of shape (rows,) or None
        The weights as float64, or None for ``value=None``. A float64 input is not copied.

    Raises
    ------
    ValueError
        If the weights are not real numbers, do not have shape ``(rows,)``, are not finite
        and nonnegative, or are all zero.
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


def _weighted_standardization(
    samples: FloatArray, weights: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return the weighted center and scale of each design column.

    The module docstring gives the formulas and the constant-column rule.

    Parameters
    ----------
    samples : ndarray of shape (n_samples, n_dimensions)
        Finite training designs, at least one row.
    weights : ndarray of shape (n_samples,)
        Nonnegative observation weights that sum to one.

    Returns
    -------
    center : ndarray of shape (n_dimensions,)
        Weighted column means. An exactly constant column gets its value.
    scale : ndarray of shape (n_dimensions,)
        Weighted column standard deviations. A constant column or a column without
        weighted spread gets 1.
    """
    constant = np.all(samples == samples[0], axis=0)
    center = np.where(constant, samples[0], weights @ samples)
    squared = weights @ (samples - center) ** 2
    denominator = 1.0 - float(np.sum(weights**2))
    variance = squared / denominator if denominator > 0 else np.zeros_like(squared)
    scale = np.sqrt(variance)
    return center, np.where(~constant & (scale > 0), scale, 1.0)
