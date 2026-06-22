"""Tracking-error metrics for output evaluation.

All functions accept arrays of shape ``(N,)`` (single channel) or
``(N, p)`` (multi-channel).  When multi-channel arrays are supplied the
metrics are computed per-channel and returned as 1-D arrays.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from numpy.typing import NDArray


def rmse(reference: NDArray, actual: NDArray) -> float | NDArray:
    """Root-mean-square error between *reference* and *actual*."""
    err = np.asarray(reference) - np.asarray(actual)
    return float(np.sqrt(np.mean(err ** 2))) if err.ndim == 1 else np.sqrt(np.mean(err ** 2, axis=0))


def mean_error(reference: NDArray, actual: NDArray) -> float | NDArray:
    """Mean absolute error between *reference* and *actual*."""
    err = np.abs(np.asarray(reference) - np.asarray(actual))
    return float(np.mean(err)) if err.ndim == 1 else np.mean(err, axis=0)


def max_error(reference: NDArray, actual: NDArray) -> float | NDArray:
    """Maximum absolute error between *reference* and *actual*."""
    err = np.abs(np.asarray(reference) - np.asarray(actual))
    return float(np.max(err)) if err.ndim == 1 else np.max(err, axis=0)


def min_error(reference: NDArray, actual: NDArray) -> float | NDArray:
    """Minimum absolute error between *reference* and *actual*."""
    err = np.abs(np.asarray(reference) - np.asarray(actual))
    return float(np.min(err)) if err.ndim == 1 else np.min(err, axis=0)


def compute_output_statistics(
    reference: NDArray,
    actual: NDArray,
    channel_names: list[str] | None = None,
) -> Dict[str, Dict[str, float]]:
    """Compute min/max/mean/RMSE statistics per output channel.

    Parameters
    ----------
    reference : NDArray, shape (N, p)
        Reference output trajectory.
    actual : NDArray, shape (N, p)
        Actual output trajectory.
    channel_names : list of str, optional
        Human-readable names for each channel.  Defaults to
        ``["ch_0", "ch_1", …]``.

    Returns
    -------
    stats : dict
        Nested dictionary ``{channel_name: {metric_name: value}}``.
    """
    reference = np.atleast_2d(reference)
    actual = np.atleast_2d(actual)
    n_channels = reference.shape[1]

    if channel_names is None:
        channel_names = [f"ch_{i}" for i in range(n_channels)]

    stats: Dict[str, Dict[str, float]] = {}
    for i, name in enumerate(channel_names):
        ref_i = reference[:, i]
        act_i = actual[:, i]
        stats[name] = {
            "Min Error": float(min_error(ref_i, act_i)),
            "Max Error": float(max_error(ref_i, act_i)),
            "Mean Error": float(mean_error(ref_i, act_i)),
            "RMSE": float(rmse(ref_i, act_i)),
        }
    return stats
