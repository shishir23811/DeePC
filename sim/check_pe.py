"""Hankel matrix construction and persistency-of-excitation checks.

These utilities are used both during offline data collection (to verify
PE of the input signal) and inside the DeePC controller (to build the
data-driven predictor).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numpy.typing import NDArray


def hankel(data: NDArray, L: int) -> NDArray:
    """Build a block-Hankel matrix from multi-dimensional time-series data.

    For data of shape ``(T, d)`` and depth ``L``, the output matrix has
    shape ``(d·L, T − L + 1)``.  Each column stacks ``L`` consecutive
    ``d``-dimensional samples.

    Parameters
    ----------
    data : NDArray, shape (T, d)
        Time-series data.  Each row is one time step.
    L : int
        Hankel depth (number of block rows).

    Returns
    -------
    H : NDArray, shape (d*L, T-L+1)
        Block-Hankel matrix.
    """
    data = np.atleast_2d(data)
    T, d = data.shape
    if L > T:
        raise ValueError(
            f"Hankel depth L={L} exceeds data length T={T}."
        )

    n_cols = T - L + 1
    H = np.empty((d * L, n_cols))

    for i in range(L):
        H[i * d : (i + 1) * d, :] = data[i : i + n_cols, :].T

    return H


def check_persistency(
    U: NDArray,
    L: int,
) -> Tuple[bool, int, int]:
    """Check whether an input sequence is persistently exciting of order L.

    An input sequence ``u(0), …, u(T−1)`` of dimension ``m`` is
    persistently exciting of order ``L`` if the Hankel matrix ``H_L(u)``
    has full row rank, i.e. ``rank(H_L(u)) >= m · L``.

    Parameters
    ----------
    U : NDArray, shape (T, m)
        Input trajectory.
    L : int
        Required PE order.

    Returns
    -------
    is_pe : bool
        ``True`` if the rank condition is satisfied.
    rank : int
        Numerical rank of the Hankel matrix.
    required_rank : int
        Minimum required rank ``m · L``.
    """
    U = np.atleast_2d(U)
    H = hankel(U, L)
    rank = int(np.linalg.matrix_rank(H))
    required_rank = H.shape[0]  # m * L
    return rank >= required_rank, rank, required_rank
